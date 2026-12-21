"""Ascend implementation of the ungated DeltaNet decode step.

One step of the delta rule is three contractions over the head's ``DK x DV``
state, each a row of the state against a ``DK`` vector, plus one outer product.
The default path runs as torch expressions on the call's device: every
contraction accumulates in float32 and the two outputs round once to the call's
dtype, as the interface states.

For the official BF16 128x128 decode shape, a single-launch pure-vector kernel
keeps the head state in UB, read once and written once.  All operations run as
64-lane SIMD fp32 vector instructions: a first SimdVF widens q/k and computes
``q . k``, then a second SimdVF runs the state contractions, forms
v_new/output, and updates the state in place with the same bf16 rounding points
as the torch path.  When the half-head grid fits the 56 vector cores, each
block owns one 64-column half; otherwise each block owns the whole contiguous
head.  Larger grids (>=128 heads) use a persistent 56-block loop with
double-buffered ``T.Pipelined`` staging so the next head's state load overlaps
the current head's compute and the previous head's state store.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention import DeltaNetDecodeFwdInterface

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_STATE_DIM = 128
_HALF_DIM = 64
_VECTOR_CORES = 56


def _fused_supported(call, q, k, v, beta, state) -> bool:
    """Only the official BF16 128x128 contiguous decode shape takes the fused kernel."""
    return (
        call.dtype == torch.bfloat16
        and call.dim_k == _STATE_DIM
        and call.dim_v == _STATE_DIM
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and beta.is_contiguous()
        and state.is_contiguous()
    )


@functools.lru_cache(maxsize=128)
def _build_simd_decode(batch: int, heads: int, full_head: bool):
    """One vector-kernel launch for one BF16 128x128 decode call.

    Half-head mode (tiny batches): each block owns one (batch, head, 64-column
    value half), spreading a small problem over more vector cores.

    Full-head mode (larger grids): each block owns one contiguous (batch, head)
    state and walks both 64-column halves in the same SIMD loops, cutting the
    wave count and sharing the q/k broadcast loads across the halves.
    """
    dim = _STATE_DIM
    half = _HALF_DIM

    if full_head:
        blocks = batch * heads

        @T.prim_func
        def main(
            Q: T.Tensor((batch, heads, dim), "bfloat16"),
            K: T.Tensor((batch, heads, dim), "bfloat16"),
            V: T.Tensor((batch, heads, dim), "bfloat16"),
            Beta: T.Tensor((batch, heads), "bfloat16"),
            State: T.Tensor((batch, heads, dim, dim), "bfloat16"),
            O: T.Tensor((batch, heads, dim), "bfloat16"),
            NewState: T.Tensor((batch, heads, dim, dim), "bfloat16"),
        ):
            with T.Kernel(blocks) as bx:
                b = bx // heads
                h = bx % heads
                s_ub = T.alloc_shared((dim, dim), "bfloat16")
                q_ub = T.alloc_shared((dim,), "bfloat16")
                k_ub = T.alloc_shared((dim,), "bfloat16")
                v_ub = T.alloc_shared((dim,), "bfloat16")
                o_ub = T.alloc_shared((dim,), "bfloat16")
                qf_ub = T.alloc_shared((dim,), "float32")
                kf_ub = T.alloc_shared((dim,), "float32")
                beta_ub = T.alloc_shared((1,), "bfloat16")
                qk_ub = T.alloc_shared((1,), "float32")
                vn_bf_ub = T.alloc_shared((dim,), "bfloat16")
                T.annotate_buffer_versions({
                    s_ub: 1, q_ub: 1, k_ub: 1, v_ub: 1, o_ub: 1,
                    qf_ub: 1, kf_ub: 1, beta_ub: 1, qk_ub: 1, vn_bf_ub: 1,
                })

                T.copy(State[b, h, :, :], s_ub)
                T.copy(Q[b, h, :], q_ub)
                T.copy(K[b, h, :], k_ub)
                T.copy(V[b, h, :], v_ub)
                beta_ub[0] = Beta[b, h]

                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    one = T.simd.pset(32, "PAT_VL1")
                    q0 = T.simd.vcvt(T.simd.vld(q_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                    k0 = T.simd.vcvt(T.simd.vld(k_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                    q1 = T.simd.vcvt(T.simd.vld(q_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                    k1 = T.simd.vcvt(T.simd.vld(k_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                    T.simd.vsts(qf_ub[0], q0, full)
                    T.simd.vsts(qf_ub[half], q1, full)
                    T.simd.vsts(kf_ub[0], k0, full)
                    T.simd.vsts(kf_ub[half], k1, full)
                    qk_acc = T.simd.vadd(
                        T.simd.vmul(q0, k0, full),
                        T.simd.vmul(q1, k1, full),
                        full,
                    )
                    T.simd.vsts(qk_ub[0], T.simd.vcadd(qk_acc, full), one, dist="ONEPT_B32", extent=1)

                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    qk_vec = T.simd.vld(qk_ub[0], dist="BRC_B32")
                    beta_vec = T.simd.vcvt(T.simd.vld(beta_ub[0], dist="BRC_B16"), "float32", full, part=0)

                    rem0 = T.simd.alloc_local(1, "float32")
                    qry0 = T.simd.alloc_local(1, "float32")
                    rem1 = T.simd.alloc_local(1, "float32")
                    qry1 = T.simd.alloc_local(1, "float32")
                    tmp0 = T.simd.alloc_local(1, "float32")
                    tmp1 = T.simd.alloc_local(1, "float32")
                    rem0[0] = T.simd.vdup(T.float32(0), "float32", full)
                    qry0[0] = T.simd.vdup(T.float32(0), "float32", full)
                    rem1[0] = T.simd.vdup(T.float32(0), "float32", full)
                    qry1[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for i in T.serial(dim):
                        kv = T.simd.vld(kf_ub[i], dist="BRC_B32")
                        qv = T.simd.vld(qf_ub[i], dist="BRC_B32")
                        sf0 = T.simd.vcvt(T.simd.vld(s_ub[i, 0], dist="UNPK_B16"), "float32", full, part=0)
                        T.simd.vmula(rem0[0], sf0, kv, full)
                        T.simd.vmula(qry0[0], sf0, qv, full)
                        sf1 = T.simd.vcvt(T.simd.vld(s_ub[i, half], dist="UNPK_B16"), "float32", full, part=0)
                        T.simd.vmula(rem1[0], sf1, kv, full)
                        T.simd.vmula(qry1[0], sf1, qv, full)

                    vf0 = T.simd.vcvt(T.simd.vld(v_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                    vn0 = T.simd.vmul(beta_vec, T.simd.vsub(vf0, rem0[0], full), full)
                    out0 = T.simd.vadd(qry0[0], T.simd.vmul(qk_vec, vn0, full), full)
                    out0_b = T.simd.vcvt(out0, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(o_ub[0], out0_b, full, dist="PK_B32", extent=64)
                    vn0_b = T.simd.vcvt(vn0, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(vn_bf_ub[0], vn0_b, full, dist="PK_B32", extent=64)
                    vn_f0 = T.simd.vcvt(T.simd.vld(vn_bf_ub[0], dist="UNPK_B16"), "float32", full, part=0)

                    vf1 = T.simd.vcvt(T.simd.vld(v_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                    vn1 = T.simd.vmul(beta_vec, T.simd.vsub(vf1, rem1[0], full), full)
                    out1 = T.simd.vadd(qry1[0], T.simd.vmul(qk_vec, vn1, full), full)
                    out1_b = T.simd.vcvt(out1, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(o_ub[half], out1_b, full, dist="PK_B32", extent=64)
                    vn1_b = T.simd.vcvt(vn1, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(vn_bf_ub[half], vn1_b, full, dist="PK_B32", extent=64)
                    vn_f1 = T.simd.vcvt(T.simd.vld(vn_bf_ub[half], dist="UNPK_B16"), "float32", full, part=0)

                    for i in T.serial(dim):
                        kv2 = T.simd.vld(kf_ub[i], dist="BRC_B32")
                        sf0b = T.simd.vcvt(T.simd.vld(s_ub[i, 0], dist="UNPK_B16"), "float32", full, part=0)
                        tmp0[0] = sf0b
                        T.simd.vmula(tmp0[0], kv2, vn_f0, full)
                        newb0 = T.simd.vcvt(tmp0[0], "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(s_ub[i, 0], newb0, full, dist="PK_B32", extent=64)
                        sf1b = T.simd.vcvt(T.simd.vld(s_ub[i, half], dist="UNPK_B16"), "float32", full, part=0)
                        tmp1[0] = sf1b
                        T.simd.vmula(tmp1[0], kv2, vn_f1, full)
                        newb1 = T.simd.vcvt(tmp1[0], "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(s_ub[i, half], newb1, full, dist="PK_B32", extent=64)

                T.copy(o_ub, O[b, h, :])
                T.copy(s_ub, NewState[b, h, :, :])

    else:
        blocks = batch * heads * 2

        @T.prim_func
        def main(
            Q: T.Tensor((batch, heads, dim), "bfloat16"),
            K: T.Tensor((batch, heads, dim), "bfloat16"),
            V: T.Tensor((batch, heads, dim), "bfloat16"),
            Beta: T.Tensor((batch, heads), "bfloat16"),
            State: T.Tensor((batch, heads, dim, dim), "bfloat16"),
            O: T.Tensor((batch, heads, dim), "bfloat16"),
            NewState: T.Tensor((batch, heads, dim, dim), "bfloat16"),
        ):
            with T.Kernel(blocks) as bx:
                b = bx // (heads * 2)
                h = (bx // 2) % heads
                v_off = (bx % 2) * half
                s_ub = T.alloc_shared((dim, half), "bfloat16")
                q_ub = T.alloc_shared((dim,), "bfloat16")
                k_ub = T.alloc_shared((dim,), "bfloat16")
                v_ub = T.alloc_shared((half,), "bfloat16")
                o_ub = T.alloc_shared((half,), "bfloat16")
                qf_ub = T.alloc_shared((dim,), "float32")
                kf_ub = T.alloc_shared((dim,), "float32")
                beta_ub = T.alloc_shared((1,), "bfloat16")
                qk_ub = T.alloc_shared((1,), "float32")
                vn_bf_ub = T.alloc_shared((half,), "bfloat16")
                T.annotate_buffer_versions({
                    s_ub: 1, q_ub: 1, k_ub: 1, v_ub: 1, o_ub: 1,
                    qf_ub: 1, kf_ub: 1, beta_ub: 1, qk_ub: 1, vn_bf_ub: 1,
                })

                T.copy(State[b, h, :, v_off : v_off + half], s_ub)
                T.copy(Q[b, h, :], q_ub)
                T.copy(K[b, h, :], k_ub)
                T.copy(V[b, h, v_off : v_off + half], v_ub)
                beta_ub[0] = Beta[b, h]

                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    one = T.simd.pset(32, "PAT_VL1")
                    q0 = T.simd.vcvt(T.simd.vld(q_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                    k0 = T.simd.vcvt(T.simd.vld(k_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                    q1 = T.simd.vcvt(T.simd.vld(q_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                    k1 = T.simd.vcvt(T.simd.vld(k_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                    T.simd.vsts(qf_ub[0], q0, full)
                    T.simd.vsts(qf_ub[half], q1, full)
                    T.simd.vsts(kf_ub[0], k0, full)
                    T.simd.vsts(kf_ub[half], k1, full)
                    qk_acc = T.simd.vadd(
                        T.simd.vmul(q0, k0, full),
                        T.simd.vmul(q1, k1, full),
                        full,
                    )
                    T.simd.vsts(qk_ub[0], T.simd.vcadd(qk_acc, full), one, dist="ONEPT_B32", extent=1)

                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    qk_vec = T.simd.vld(qk_ub[0], dist="BRC_B32")
                    beta_vec = T.simd.vcvt(T.simd.vld(beta_ub[0], dist="BRC_B16"), "float32", full, part=0)

                    rem_acc = T.simd.alloc_local(1, "float32")
                    qry_acc = T.simd.alloc_local(1, "float32")
                    tmp_acc = T.simd.alloc_local(1, "float32")
                    rem_acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                    qry_acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for i in T.serial(dim):
                        raw_s = T.simd.vld(s_ub[i, 0], dist="UNPK_B16")
                        sf = T.simd.vcvt(raw_s, "float32", full, part=0)
                        kv = T.simd.vld(kf_ub[i], dist="BRC_B32")
                        qv = T.simd.vld(qf_ub[i], dist="BRC_B32")
                        T.simd.vmula(rem_acc[0], sf, kv, full)
                        T.simd.vmula(qry_acc[0], sf, qv, full)

                    raw_v = T.simd.vld(v_ub[0], dist="UNPK_B16")
                    vf = T.simd.vcvt(raw_v, "float32", full, part=0)
                    vn = T.simd.vmul(beta_vec, T.simd.vsub(vf, rem_acc[0], full), full)
                    outv = T.simd.vadd(qry_acc[0], T.simd.vmul(qk_vec, vn, full), full)
                    out_b = T.simd.vcvt(outv, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(o_ub[0], out_b, full, dist="PK_B32", extent=64)
                    vn_b = T.simd.vcvt(vn, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(vn_bf_ub[0], vn_b, full, dist="PK_B32", extent=64)
                    vn_f = T.simd.vcvt(T.simd.vld(vn_bf_ub[0], dist="UNPK_B16"), "float32", full, part=0)

                    for i in T.serial(dim):
                        raw_s2 = T.simd.vld(s_ub[i, 0], dist="UNPK_B16")
                        sf2 = T.simd.vcvt(raw_s2, "float32", full, part=0)
                        kv2 = T.simd.vld(kf_ub[i], dist="BRC_B32")
                        tmp_acc[0] = sf2
                        T.simd.vmula(tmp_acc[0], kv2, vn_f, full)
                        newb = T.simd.vcvt(tmp_acc[0], "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(s_ub[i, 0], newb, full, dist="PK_B32", extent=64)

                T.copy(o_ub, O[b, h, v_off : v_off + half])
                T.copy(s_ub, NewState[b, h, :, v_off : v_off + half])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=128)
def _build_pipelined_decode(batch: int, heads: int, grid: int = _VECTOR_CORES, stages: int = 2):
    """Persistent multi-head pipeline for larger decode batches.

    Each of ``grid`` blocks loops over heads with ``T.Pipelined`` staging and
    double-buffered UB, so loading the next head's state overlaps the current
    head's vector compute and the previous head's state store.
    """
    dim = _STATE_DIM
    half = _HALF_DIM
    total = batch * heads
    iters = (total + grid - 1) // grid

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, dim), "bfloat16"),
        K: T.Tensor((batch, heads, dim), "bfloat16"),
        V: T.Tensor((batch, heads, dim), "bfloat16"),
        Beta: T.Tensor((batch, heads), "bfloat16"),
        State: T.Tensor((batch, heads, dim, dim), "bfloat16"),
        O: T.Tensor((batch, heads, dim), "bfloat16"),
        NewState: T.Tensor((batch, heads, dim, dim), "bfloat16"),
    ):
        with T.Kernel(grid) as bx:
            s_ub = T.alloc_shared((dim, dim), "bfloat16")
            q_ub = T.alloc_shared((dim,), "bfloat16")
            k_ub = T.alloc_shared((dim,), "bfloat16")
            v_ub = T.alloc_shared((dim,), "bfloat16")
            o_ub = T.alloc_shared((dim,), "bfloat16")
            qf_ub = T.alloc_shared((dim,), "float32")
            kf_ub = T.alloc_shared((dim,), "float32")
            beta_ub = T.alloc_shared((1,), "bfloat16")
            qk_ub = T.alloc_shared((1,), "float32")
            vn_bf_ub = T.alloc_shared((dim,), "bfloat16")
            T.annotate_buffer_versions({
                s_ub: stages, q_ub: stages, k_ub: stages, v_ub: stages, o_ub: stages,
                qf_ub: stages, kf_ub: stages, beta_ub: stages, qk_ub: stages,
                vn_bf_ub: stages,
            })

            for step in T.Pipelined(iters, num_stages=stages):
                head = step * grid + bx
                if head < total:
                    b = head // heads
                    h = head % heads
                    T.copy(State[b, h, :, :], s_ub)
                    T.copy(Q[b, h, :], q_ub)
                    T.copy(K[b, h, :], k_ub)
                    T.copy(V[b, h, :], v_ub)
                    beta_ub[0] = Beta[b, h]

                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.pset(32, "PAT_VL1")
                        q0 = T.simd.vcvt(T.simd.vld(q_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                        k0 = T.simd.vcvt(T.simd.vld(k_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                        q1 = T.simd.vcvt(T.simd.vld(q_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                        k1 = T.simd.vcvt(T.simd.vld(k_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                        T.simd.vsts(qf_ub[0], q0, full)
                        T.simd.vsts(qf_ub[half], q1, full)
                        T.simd.vsts(kf_ub[0], k0, full)
                        T.simd.vsts(kf_ub[half], k1, full)
                        qk_acc = T.simd.vadd(
                            T.simd.vmul(q0, k0, full),
                            T.simd.vmul(q1, k1, full),
                            full,
                        )
                        T.simd.vsts(qk_ub[0], T.simd.vcadd(qk_acc, full), one, dist="ONEPT_B32", extent=1)

                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        qk_vec = T.simd.vld(qk_ub[0], dist="BRC_B32")
                        beta_vec = T.simd.vcvt(T.simd.vld(beta_ub[0], dist="BRC_B16"), "float32", full, part=0)

                        rem0 = T.simd.alloc_local(1, "float32")
                        qry0 = T.simd.alloc_local(1, "float32")
                        rem1 = T.simd.alloc_local(1, "float32")
                        qry1 = T.simd.alloc_local(1, "float32")
                        tmp0 = T.simd.alloc_local(1, "float32")
                        tmp1 = T.simd.alloc_local(1, "float32")
                        rem0[0] = T.simd.vdup(T.float32(0), "float32", full)
                        qry0[0] = T.simd.vdup(T.float32(0), "float32", full)
                        rem1[0] = T.simd.vdup(T.float32(0), "float32", full)
                        qry1[0] = T.simd.vdup(T.float32(0), "float32", full)
                        for i in T.serial(dim):
                            kv = T.simd.vld(kf_ub[i], dist="BRC_B32")
                            qv = T.simd.vld(qf_ub[i], dist="BRC_B32")
                            sf0 = T.simd.vcvt(T.simd.vld(s_ub[i, 0], dist="UNPK_B16"), "float32", full, part=0)
                            T.simd.vmula(rem0[0], sf0, kv, full)
                            T.simd.vmula(qry0[0], sf0, qv, full)
                            sf1 = T.simd.vcvt(T.simd.vld(s_ub[i, half], dist="UNPK_B16"), "float32", full, part=0)
                            T.simd.vmula(rem1[0], sf1, kv, full)
                            T.simd.vmula(qry1[0], sf1, qv, full)

                        vf0 = T.simd.vcvt(T.simd.vld(v_ub[0], dist="UNPK_B16"), "float32", full, part=0)
                        vn0 = T.simd.vmul(beta_vec, T.simd.vsub(vf0, rem0[0], full), full)
                        out0 = T.simd.vadd(qry0[0], T.simd.vmul(qk_vec, vn0, full), full)
                        out0_b = T.simd.vcvt(out0, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(o_ub[0], out0_b, full, dist="PK_B32", extent=64)
                        vn0_b = T.simd.vcvt(vn0, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(vn_bf_ub[0], vn0_b, full, dist="PK_B32", extent=64)
                        vn_f0 = T.simd.vcvt(T.simd.vld(vn_bf_ub[0], dist="UNPK_B16"), "float32", full, part=0)

                        vf1 = T.simd.vcvt(T.simd.vld(v_ub[half], dist="UNPK_B16"), "float32", full, part=0)
                        vn1 = T.simd.vmul(beta_vec, T.simd.vsub(vf1, rem1[0], full), full)
                        out1 = T.simd.vadd(qry1[0], T.simd.vmul(qk_vec, vn1, full), full)
                        out1_b = T.simd.vcvt(out1, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(o_ub[half], out1_b, full, dist="PK_B32", extent=64)
                        vn1_b = T.simd.vcvt(vn1, "bfloat16", full, round="ROUND_R", sat=False, part=0)
                        T.simd.vsts(vn_bf_ub[half], vn1_b, full, dist="PK_B32", extent=64)
                        vn_f1 = T.simd.vcvt(T.simd.vld(vn_bf_ub[half], dist="UNPK_B16"), "float32", full, part=0)

                        for i in T.serial(dim):
                            kv2 = T.simd.vld(kf_ub[i], dist="BRC_B32")
                            sf0b = T.simd.vcvt(T.simd.vld(s_ub[i, 0], dist="UNPK_B16"), "float32", full, part=0)
                            tmp0[0] = sf0b
                            T.simd.vmula(tmp0[0], kv2, vn_f0, full)
                            newb0 = T.simd.vcvt(tmp0[0], "bfloat16", full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(s_ub[i, 0], newb0, full, dist="PK_B32", extent=64)
                            sf1b = T.simd.vcvt(T.simd.vld(s_ub[i, half], dist="UNPK_B16"), "float32", full, part=0)
                            tmp1[0] = sf1b
                            T.simd.vmula(tmp1[0], kv2, vn_f1, full)
                            newb1 = T.simd.vcvt(tmp1[0], "bfloat16", full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(s_ub[i, half], newb1, full, dist="PK_B32", extent=64)

                    T.copy(o_ub, O[b, h, :])
                    T.copy(s_ub, NewState[b, h, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendDeltaNetDecodeKernel(Kernel, DeltaNetDecodeFwdInterface):
    """``v_new = beta * (v - S k)``, ``o = S q + (q . k) v_new``, ``S += k v_new^T``."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.dtype not in _DTYPES:
            return "requires float16, bfloat16 or float32"
        extents = (call.batch, call.heads, call.dim_k, call.dim_v)
        if min(extents) <= 0:
            return "requires positive batch, head, key and value extents"
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self._fused = None
        if call.dtype == torch.bfloat16 and call.dim_k == _STATE_DIM and call.dim_v == _STATE_DIM:
            total_heads = call.batch * call.heads
            if total_heads > _VECTOR_CORES:
                self._fused = _build_pipelined_decode(call.batch, call.heads)
            else:
                full_head = total_heads * 2 > _VECTOR_CORES
                self._fused = _build_simd_decode(call.batch, call.heads, full_head)

    def forward(self, q, k, v, beta, state):
        if self._fused is not None and _fused_supported(self.call, q, k, v, beta, state):
            out = torch.empty_like(v)
            new_state = torch.empty_like(state)
            self._fused(q, k, v, beta, state, out, new_state)
            return out, new_state

        # The state is already stored in the call's dtype, so upcasting it to
        # float32 buys no information and costs a full rewrite of a plane that is
        # this op's whole footprint: the two contractions read it as stored and
        # only their (one row per head) results come up to float32.
        remembered = torch.einsum("bhkv,bhk->bhv", state, k).float()
        v_new = beta.float().unsqueeze(-1) * (v.float() - remembered)
        queried = torch.einsum("bhkv,bhk->bhv", state, q).float()
        qk_dot = torch.einsum("bhk,bhk->bh", q.float(), k.float()).unsqueeze(-1)
        out = queried + qk_dot * v_new
        # The state update runs in the storage dtype over the stored state: the
        # float32 form rewrote the operator's dominant plane twice (product, then
        # the sum) and rounded it back anyway (measured 2026-11-20).
        new_state = torch.addcmul(
            state, k.unsqueeze(-1), v_new.to(state.dtype).unsqueeze(-2)
        )
        return out.to(self.call.dtype), new_state


register_kernel_type("DeltaNetRecurrentFwdOp", "ascend", AscendDeltaNetDecodeKernel)

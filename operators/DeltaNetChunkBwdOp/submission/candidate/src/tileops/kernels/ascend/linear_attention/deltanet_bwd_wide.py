"""DK = DV = 128 stage kernels for DeltaNet chunk backward.

These are separate functions from the 64 x 64 kernels in ``deltanet_bwd_dual`` so the
default 64 path is byte-for-byte untouched.  Geometry is fixed at the one wide shape the
manifest serves:

    chunk = 64, dim_k = dim_v = 128, NBK = NBV = 2, Cube tile 64 x 64.

Every cross-tile reduction (over ``bk`` / ``bv``) happens in the fp32 L0C accumulator or
in a fp32 UB buffer; a value is cast to the compute dtype only at the final GEMM input or
the final store.  ``T.dual_copy`` splits a 128-row logical tile into the two AIVs' 64-row
halves; the 64-wide vector blocks are reused per N tile (``n_bv`` / ``n_k`` loops).

Only bfloat16/float16 and chunk 64 are served; float32 and other wide shapes are refused
by the caller.
"""

import functools

import tilelang
import tilelang.ascend.language as T

from .deltanet_bwd import MAD_K
from .deltanet_bwd_dual import _l2_streaming_hint


def _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk):
    """Mode-5 hint for single-consumer GM reads, gated by the working set.

    The five intermediates dominate: at >=96 MiB the streams exceed L2 and
    "notalloc_clean" stops them from evicting each other; below that the
    default policy is kept so small shapes are byte-identical.
    """
    nc = length // chunk
    esz = 2  # float16 / bfloat16
    inputs = 6 * batch * heads * length * max(dim_k, dim_v) * esz
    state = batch * heads * (nc + 1) * dim_k * dim_v * 4
    per_chunk = (chunk * dim_v * esz + chunk * chunk * esz
                 + dim_k * dim_v * 4 + dim_k * dim_v * 4 + chunk * dim_v * esz)
    interm = batch * heads * nc * per_chunk
    return "notalloc_clean" if inputs + state + interm > 96 * 1024 * 1024 else 0

__all__ = [
    "wide_plan",
    "_stage1_dual_wide",
    "_stage2_dual_wide",
    "_stage3_dual_wide",
]


def wide_plan(chunk, dim_k, dim_v, dtype):
    """Return the wide tiling, or ``None`` when this is not the served 128 square."""
    if dtype not in ("float16", "bfloat16"):
        return None
    if chunk != MAD_K or dim_k != 2 * MAD_K or dim_v != 2 * MAD_K:
        return None
    return {
        "chunk": chunk,
        "bk": MAD_K,
        "bv": MAD_K,
        "dim_k": dim_k,
        "dim_v": dim_v,
        "ub": 0,
        "l1": 0,
        "l0c": 0,
        "ds_gm": False,
    }


@functools.lru_cache(maxsize=32)
def _stage1_dual_wide(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """vn = u - w Sp, MT = triu(k q^T), qdo = q^T do for 128 x 128."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 1 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        VN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            vn_ub = T.alloc_shared((half, bv), dtype)
            s_dt = T.alloc_shared((half, bv), dtype)
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (vn_ub, s_dt, s_land, small, cc_dt)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)

                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        T.dual_copy(U[request, head, row0 : row0 + ck, j0 : j0 + bv],
                                    vn_ub, l2_cache_ctrl=_L2)
                        # Sp for this bv, filled one 64-row bk block at a time so the
                        # 128 x 64 landing stays a legal 2:1 dual_copy.
                        for bk in range(n_k):
                            b0 = bk * MAD_K
                            T.dual_copy(
                                S[request, head, ci, b0 : b0 + MAD_K, j0 : j0 + bv],
                                s_land, l2_cache_ctrl=_L2)
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(half, bv):
                                    s_dt[i, j] = T.cast(s_land[i, j], dtype)
                            T.dual_copy(s_dt, sp_col_l1[b0 : b0 + MAD_K, 0:bv])

                        # G01 vn = u - sum_bk w[:, bk] Sp[bk, bv]
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(w_l1[0:ck, c0 : c0 + MAD_K],
                                   left_l0[0:ck, 0:MAD_K])
                            T.copy(sp_col_l1[c0 : c0 + MAD_K, 0:bv],
                                   right_nt[0:MAD_K, 0:bv])
                            T.gemm(left_l0[0:ck, 0:MAD_K],
                                   right_nt[0:MAD_K, 0:bv],
                                   acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                        T.dual_copy(acc_v[0:ck, 0:bv], small)
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(half, bv):
                                vn_ub[i, j] = T.cast(
                                    T.cast(vn_ub[i, j], "float32") - small[i, j],
                                    dtype)
                        T.dual_copy(vn_ub, VN[request, head, ci, :, j0 : j0 + bv])

                        # G04 Mt = triu(k q^T) once per chunk, between G01 and G03 so
                        # the 64 case keeps the same issue order.
                        if bv_i == 0:
                            for mad in range(dk_mad):
                                c0 = mad * MAD_K
                                T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                                       left_l0[0:ck, 0:MAD_K])
                                T.copy(q_l1[0:ck, c0 : c0 + MAD_K],
                                       right_t[0:ck, 0:MAD_K])
                                T.gemm(left_l0[0:ck, 0:MAD_K],
                                       right_t[0:ck, 0:MAD_K],
                                       acc_cc[0:ck, 0:ck], transpose_B=True,
                                       clear_accum=(mad == 0))
                            T.dual_copy(acc_cc[0:ck, 0:ck], small)
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(half, ck):
                                    cc_dt[i, j] = T.cast(
                                        T.if_then_else(j >= gi + i, small[i, j],
                                                       T.float32(0.0)), dtype)
                            T.dual_copy(cc_dt, MT[request, head, ci, :, :])

                        # G03 qdo[bk, bv] = q[:, bk]^T do[:, bv]
                        for bk in range(n_k):
                            b0 = bk * MAD_K
                            T.copy(qt_l1[b0 : b0 + MAD_K, 0:ck],
                                   left_l0[0:MAD_K, 0:ck])
                            T.copy(do_l1[0:ck, j0 : j0 + bv],
                                   right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:MAD_K, 0:ck],
                                   right_nt[0:ck, 0:bv],
                                   acc_ds[0:MAD_K, 0:bv], clear_accum=True)
                            T.dual_copy(acc_ds[0:MAD_K, 0:bv], s_land)
                            T.dual_copy(
                                s_land,
                                QDO[request, head, ci, b0 : b0 + MAD_K,
                                    j0 : j0 + bv])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



@functools.lru_cache(maxsize=32)
def _stage1_dual_wide_vn3_b2(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """128x128 wide S1 v3 horizontal Batch-2 (Mt + qdo, global pair grid)."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 1 b2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
    half = ck // 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            small_c = T.alloc_shared((2, half, ck), "float32")
            s_land_c = T.alloc_shared((2, half, ck), "float32")
            mt_dt = T.alloc_shared((half, 2 * ck), dtype)
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1_0 = T.alloc_l1((dim_k, ck), dtype)
            qt_l1_1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0_0 = T.alloc_l0a((ck, MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((ck, MAD_K), dtype)
            right_nt_0 = T.alloc_l0b((MAD_K, ck), dtype)
            right_nt_1 = T.alloc_l0b((MAD_K, ck), dtype)
            right_t_0 = T.alloc_l0b((ck, MAD_K), dtype)
            right_t_1 = T.alloc_l0b((ck, MAD_K), dtype)
            acc_cc_0 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_1 = T.alloc_l0c((ck, ck), "float32")
            acc_ds_0 = T.alloc_l0c((MAD_K, bv), "float32")
            acc_ds_1 = T.alloc_l0c((MAD_K, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, s_land_c, mt_dt)})

            for pstep in T.serial(T.ceildiv(n_pairs, blocks)):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], qt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], qt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)

                    # G04 Mt = triu(k q^T): K=128 in 2x64; pairs of lanes
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1_0[0:ck, c0:c0 + MAD_K], left_l0_0[0:ck, 0:MAD_K])
                        T.copy(q_l1_0[0:ck, c0:c0 + MAD_K], right_t_0[0:ck, 0:MAD_K])
                        T.gemm(left_l0_0[0:ck, 0:MAD_K], right_t_0[0:ck, 0:MAD_K],
                               acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                        T.copy(k_l1_1[0:ck, c0:c0 + MAD_K], left_l0_1[0:ck, 0:MAD_K])
                        T.copy(q_l1_1[0:ck, c0:c0 + MAD_K], right_t_1[0:ck, 0:MAD_K])
                        T.gemm(left_l0_1[0:ck, 0:MAD_K], right_t_1[0:ck, 0:MAD_K],
                               acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt_dt[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.copy(mt_dt[0:half, 0:ck], MT[req0, head0, ci0, gi:gi + half, :])
                    if total_works % 2 == 0:
                        T.copy(mt_dt[0:half, ck:2 * ck], MT[req1, head1, ci1, gi:gi + half, :])
                    else:
                        if (pair * 2 + 1) < total_works:
                            T.copy(mt_dt[0:half, ck:2 * ck], MT[req1, head1, ci1, gi:gi + half, :])

                    # G03 qdo[bk,bv] = q[:,bk]^T do[:,bv]
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        for bk in range(n_k):
                            b0 = bk * MAD_K
                            T.copy(qt_l1_0[b0:b0 + MAD_K, 0:ck], left_l0_0[0:MAD_K, 0:ck])
                            T.copy(do_l1_0[0:ck, j0:j0 + bv], right_nt_0[0:ck, 0:bv])
                            T.gemm(left_l0_0[0:MAD_K, 0:ck], right_nt_0[0:ck, 0:bv],
                                   acc_ds_0[0:MAD_K, 0:bv], clear_accum=True)
                            T.copy(qt_l1_1[b0:b0 + MAD_K, 0:ck], left_l0_1[0:MAD_K, 0:ck])
                            T.copy(do_l1_1[0:ck, j0:j0 + bv], right_nt_1[0:ck, 0:bv])
                            T.gemm(left_l0_1[0:MAD_K, 0:ck], right_nt_1[0:ck, 0:bv],
                                   acc_ds_1[0:MAD_K, 0:bv], clear_accum=True)
                            T.dual_copy(acc_ds_0[0:MAD_K, 0:bv], s_land_c[0, 0:half, 0:bv])
                            T.dual_copy(acc_ds_1[0:MAD_K, 0:bv], s_land_c[1, 0:half, 0:bv])
                            T.copy(s_land_c[0, 0:half, 0:bv],
                                   QDO[req0, head0, ci0, b0 + gi:b0 + gi + half, j0:j0 + bv])
                            if total_works % 2 == 0:
                                T.copy(s_land_c[1, 0:half, 0:bv],
                                       QDO[req1, head1, ci1, b0 + gi:b0 + gi + half, j0:j0 + bv])
                            else:
                                if (pair * 2 + 1) < total_works:
                                    T.copy(s_land_c[1, 0:half, 0:bv],
                                           QDO[req1, head1, ci1, b0 + gi:b0 + gi + half, j0:j0 + bv])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage1_dual_wide_vn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """vn = u - w Sp, MT = triu(k q^T), qdo = q^T do for 128 x 128."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 1 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (s_land, small, cc_dt)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)

                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        # G04 Mt = triu(k q^T) once per chunk, then G03 qdo.
                        if bv_i == 0:
                            for mad in range(dk_mad):
                                c0 = mad * MAD_K
                                T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                                       left_l0[0:ck, 0:MAD_K])
                                T.copy(q_l1[0:ck, c0 : c0 + MAD_K],
                                       right_t[0:ck, 0:MAD_K])
                                T.gemm(left_l0[0:ck, 0:MAD_K],
                                       right_t[0:ck, 0:MAD_K],
                                       acc_cc[0:ck, 0:ck], transpose_B=True,
                                       clear_accum=(mad == 0))
                            T.dual_copy(acc_cc[0:ck, 0:ck], small)
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(half, ck):
                                    cc_dt[i, j] = T.cast(
                                        T.if_then_else(j >= gi + i, small[i, j],
                                                       T.float32(0.0)), dtype)
                            T.dual_copy(cc_dt, MT[request, head, ci, :, :])

                        # G03 qdo[bk, bv] = q[:, bk]^T do[:, bv]
                        for bk in range(n_k):
                            b0 = bk * MAD_K
                            T.copy(qt_l1[b0 : b0 + MAD_K, 0:ck],
                                   left_l0[0:MAD_K, 0:ck])
                            T.copy(do_l1[0:ck, j0 : j0 + bv],
                                   right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:MAD_K, 0:ck],
                                   right_nt[0:ck, 0:bv],
                                   acc_ds[0:MAD_K, 0:bv], clear_accum=True)
                            T.dual_copy(acc_ds[0:MAD_K, 0:bv], s_land)
                            T.dual_copy(
                                s_land,
                                QDO[request, head, ci, b0 : b0 + MAD_K,
                                    j0 : j0 + bv])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

@functools.lru_cache(maxsize=32)
def _stage2_dual_wide(batch, heads, length, dim_k, dim_v, chunk, dtype):
    """Serial dS walk for 128 x 128, full fp32 dS in UB (32 KiB per AIV)."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    for bv_i in range(n_bv):
                        T.simd.vsts(ds[i, bv_i * bv], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                T.copy(MT[request, head, ci, :, :], mt_l1, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[request, head, ci, :, :])

                for bv_i in range(n_bv):
                    j0 = bv_i * bv
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16",
                                        extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)

                    # dvn[:, bv] = Mt do[:, bv] + sum_bk k[:, bk] dS[bk, bv]
                    T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(do_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=True)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv],
                               right_nt[0:MAD_K, 0:bv])
                        T.gemm(left_l0[0:ck, 0:MAD_K],
                               right_nt[0:MAD_K, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=False)
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_c):
                            v = T.simd.vld(small[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16",
                                        extent=64)
                    T.dual_copy(du_ub,
                                DVN[request, head, ci, :, j0 : j0 + bv])
                    T.dual_copy(du_ub, du_l1)

                    # dS[bk, bv] -= w[:, bk]^T dvn[:, bv]
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            s = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, j0], T.simd.vsub(v, s, m32), m32)
                    T.dual_copy(QDO[request, head, ci, :, j0 : j0 + bv], ds_land, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            s = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, j0], T.simd.vadd(v, s, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage3_dual_wide(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """All chunk-parallel gradients for 128 x 128, fp32 across every bk/bv reduction."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 3 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        BETA: T.Tensor((batch, heads, length), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        AW: T.Tensor((batch, heads, length, chunk), dtype),
        AU: T.Tensor((batch, heads, length, chunk), dtype),
        VN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            v_ub = T.alloc_shared((half, dim_v), dtype)
            vn_ub = T.alloc_shared((half, bv), dtype)
            sds_dt = T.alloc_shared((half, bv), dtype)
            beta_tmp = T.alloc_shared((half,), dtype)
            beta_col_dt = T.alloc_shared((ck,), dtype)
            cc_dt = T.alloc_shared((half, ck), dtype)
            cc_f32 = T.alloc_shared((half, ck), "float32")
            small = T.alloc_shared((half, ck), "float32")
            tk_f32 = T.alloc_shared((half, dim_k), "float32")
            wide_f32 = T.alloc_shared((half, dim_k), "float32")
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, dim_v), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, dim_v), dtype)
            vn_l1 = T.alloc_l1((ck, dim_v), dtype)
            du_l1 = T.alloc_l1((ck, dim_v), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, sds_dt, beta_tmp, beta_col_dt,
                                cc_dt, cc_f32, small, tk_f32, wide_f32, beta_col,
                                dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1,
                           transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1,
                           transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.copy(VN[request, head, ci, :, :], vn_l1, l2_cache_ctrl=_L2)
                    T.copy(DVN[request, head, ci, :, :], du_l1, l2_cache_ctrl=_L2)

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp[i], bt, one16,
                                        dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s[i], zero32, one32,
                                        dist="ONEPT_B32", extent=1)

                    # Sp and dS, full 128 x 128 in L1, filled one 64 x 64 tile at a
                    # time so every UB landing is a legal 2:1 dual_copy.
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        for bk in range(n_k):
                            b0 = bk * ck
                            T.dual_copy(
                                S[request, head, ci, b0 : b0 + ck, j0 : j0 + bv],
                                small, l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(small[i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(sds_dt[i, 0], aa, m16,
                                                dist="NORM_B16", extent=64)
                            T.dual_copy(sds_dt,
                                        sp_col_l1[b0 : b0 + ck, j0 : j0 + bv])
                            T.dual_copy(
                                DS[request, head, ci, b0 : b0 + ck, j0 : j0 + bv],
                                cc_f32, l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(cc_f32[i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(sds_dt[i, 0], aa, m16,
                                                dist="NORM_B16", extent=64)
                            T.dual_copy(sds_dt,
                                        ds_col_l1[b0 : b0 + ck, j0 : j0 + bv])

                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        # G02 dq += do[:, bv] Sp[:, bv]^T  (K = DV over bv)
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dq[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G06t dM += do[:, bv] vn[:, bv]^T
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(vn_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_dm[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G09 dk += vn[:, bv] dS[:, bv]^T
                        T.copy(vn_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(ds_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dk[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G11 dw += du[:, bv] Sp[:, bv]^T
                        T.copy(du_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dw[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G16 dAinv += du[:, bv] v[:, bv]^T
                        T.copy(du_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(v_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G14 tv = Au^T du[:, bv]
                        T.copy(aut_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(du_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(acc_v[0:ck, 0:bv], small)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vmul(v, bb, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(vn_ub[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(vn_ub,
                                    DVO[request, head, row0 : row0 + ck,
                                        j0 : j0 + bv])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                packed = T.simd.vld(v_ub[i, j0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                vv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small[i, 0],
                                            T.simd.vmul(v, vv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                            one, dist="ONEPT_B32", extent=1)

                    # dw = -G11, landed full then sliced in UB (L0C->UB is
                    # zero-origin only)
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32[i, c0])
                                p = T.simd.vmuls(v, T.float32(-1.0), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, dw_l1[0:ck, c0 : c0 + ck])

                    # dM -> dqk = tril(dM)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dqk_l1)

                    # G07 dq += dqk k ; G08 dk += dqk^T q
                    T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dqk_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                    T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], transpose_A=True,
                           clear_accum=False)

                    # dq -> GM, landed full then sliced in UB
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32[i, c0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt,
                                    DQ[request, head, row0 : row0 + ck,
                                       c0 : c0 + ck])

                    # G13b tk = Aw^T dw (full 128 columns, fp32 in UB)
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=True)
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], tk_f32)
                    # dbeta += rowsum(tk * k), fp32 across both bk halves
                    for m in range(n_k):
                        c0 = m * ck
                        T.dual_copy(K[request, head, row0 : row0 + ck,
                                      c0 : c0 + ck], cc_dt, l2_cache_ctrl=_L2)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                tk = T.simd.vld(tk_f32[i, c0])
                                packed = T.simd.vld(cc_dt[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                kv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small[i, 0],
                                            T.simd.vmul(tk, kv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                            one, dist="ONEPT_B32", extent=1)

                    # G15 dAinv += dw k^T (fp32 over both bk halves)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(dw_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=False)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        beta_vec = T.simd.vld(beta_col[0])
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, da_l1)

                    # G17 X = Aw^T dAinv ; G18 dP = X Aw^T
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(da_l1[0:ck, 0:ck], right_nt[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dp1_l1)
                    T.copy(dp1_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(aw_l1[0:ck, 0:ck], right_t[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_t[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32),
                                             T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dg_l1)

                    # G19 kk = k k^T (fp32 over both bk halves)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32[i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small[i, 0])
                            T.simd.vsts(small[i, 0], T.simd.vmul(v, neg, m32), m32)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small[i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                        one, dist="ONEPT_B32", extent=1)

                    # G20/G21 dk += dG k + dG^T k
                    T.copy(dg_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                    T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], transpose_A=True,
                           clear_accum=False)

                    # dk -> GM (+ beta*tk), landed full then sliced in UB
                    T.dual_copy(acc_dk[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                dk = T.simd.vld(wide_f32[i, c0])
                                tk = T.simd.vld(tk_f32[i, c0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt,
                                    DKO[request, head, row0 : row0 + ck,
                                        c0 : c0 + ck])

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL32")
                        v = T.simd.vld(dbeta_s[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp[0], aa, m16, dist="NORM_B16",
                                    extent=32)
                    T.copy(beta_tmp,
                           DBETA[request, head, row0 + gi : row0 + gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



@functools.lru_cache(maxsize=32)
def _stage3_dual_wide_vn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """All chunk-parallel gradients for 128 x 128, fp32 across every bk/bv reduction."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 3 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        BETA: T.Tensor((batch, heads, length), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        AW: T.Tensor((batch, heads, length, chunk), dtype),
        AU: T.Tensor((batch, heads, length, chunk), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            v_ub = T.alloc_shared((half, dim_v), dtype)
            vn_ub = T.alloc_shared((half, bv), dtype)
            sds_dt = T.alloc_shared((half, bv), dtype)
            beta_tmp = T.alloc_shared((half,), dtype)
            beta_col_dt = T.alloc_shared((ck,), dtype)
            cc_dt = T.alloc_shared((half, ck), dtype)
            cc_f32 = T.alloc_shared((half, ck), "float32")
            small = T.alloc_shared((half, ck), "float32")
            tk_f32 = T.alloc_shared((half, dim_k), "float32")
            wide_f32 = T.alloc_shared((half, dim_k), "float32")
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, dim_v), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, dim_v), dtype)
            vn_l1 = T.alloc_l1((ck, dim_v), dtype)
            du_l1 = T.alloc_l1((ck, dim_v), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, sds_dt, beta_tmp, beta_col_dt,
                                cc_dt, cc_f32, small, tk_f32, wide_f32, beta_col,
                                dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1,
                           transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1,
                           transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.copy(DVN[request, head, ci, :, :], du_l1, l2_cache_ctrl=_L2)

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp[i], bt, one16,
                                        dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s[i], zero32, one32,
                                        dist="ONEPT_B32", extent=1)

                    # Sp and dS, full 128 x 128 in L1, filled one 64 x 64 tile at a
                    # time so every UB landing is a legal 2:1 dual_copy.
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        for bk in range(n_k):
                            b0 = bk * ck
                            T.dual_copy(
                                S[request, head, ci, b0 : b0 + ck, j0 : j0 + bv],
                                small, l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(small[i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(sds_dt[i, 0], aa, m16,
                                                dist="NORM_B16", extent=64)
                            T.dual_copy(sds_dt,
                                        sp_col_l1[b0 : b0 + ck, j0 : j0 + bv])
                            T.dual_copy(
                                DS[request, head, ci, b0 : b0 + ck, j0 : j0 + bv],
                                cc_f32, l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(cc_f32[i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(sds_dt[i, 0], aa, m16,
                                                dist="NORM_B16", extent=64)
                            T.dual_copy(sds_dt,
                                        ds_col_l1[b0 : b0 + ck, j0 : j0 + bv])

                    # G01 vn = u - w Sp (moved from S1; Sp is ready in sp_col_l1)
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        T.dual_copy(U[request, head, row0 : row0 + ck,
                                      j0 : j0 + bv], vn_ub, l2_cache_ctrl=_L2)
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(w_l1[0:ck, c0 : c0 + MAD_K],
                                   left_l0[0:ck, 0:MAD_K])
                            T.copy(sp_col_l1[c0 : c0 + MAD_K, j0 : j0 + bv],
                                   right_nt[0:MAD_K, 0:bv])
                            T.gemm(left_l0[0:ck, 0:MAD_K],
                                   right_nt[0:MAD_K, 0:bv],
                                   acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                        T.dual_copy(acc_v[0:ck, 0:bv], small)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                packed = T.simd.vld(vn_ub[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                uv, _ = T.simd.vintlv(a0, a1)
                                p = T.simd.vsub(uv, v, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(vn_ub[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(vn_ub, vn_l1[0:ck, j0 : j0 + bv])

                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        # G02 dq += do[:, bv] Sp[:, bv]^T  (K = DV over bv)
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dq[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G06t dM += do[:, bv] vn[:, bv]^T
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(vn_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_dm[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G09 dk += vn[:, bv] dS[:, bv]^T
                        T.copy(vn_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(ds_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dk[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G11 dw += du[:, bv] Sp[:, bv]^T
                        T.copy(du_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, j0 : j0 + bv],
                               right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dw[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G16 dAinv += du[:, bv] v[:, bv]^T
                        T.copy(du_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(v_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G14 tv = Au^T du[:, bv]
                        T.copy(aut_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(du_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(acc_v[0:ck, 0:bv], small)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vmul(v, bb, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(vn_ub[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(vn_ub,
                                    DVO[request, head, row0 : row0 + ck,
                                        j0 : j0 + bv])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                packed = T.simd.vld(v_ub[i, j0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                vv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small[i, 0],
                                            T.simd.vmul(v, vv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                            one, dist="ONEPT_B32", extent=1)

                    # dw = -G11, landed full then sliced in UB (L0C->UB is
                    # zero-origin only)
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32[i, c0])
                                p = T.simd.vmuls(v, T.float32(-1.0), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, dw_l1[0:ck, c0 : c0 + ck])

                    # dM -> dqk = tril(dM)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dqk_l1)

                    # G07 dq += dqk k ; G08 dk += dqk^T q
                    T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dqk_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                    T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], transpose_A=True,
                           clear_accum=False)

                    # dq -> GM, landed full then sliced in UB
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32[i, c0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt,
                                    DQ[request, head, row0 : row0 + ck,
                                       c0 : c0 + ck])

                    # G13b tk = Aw^T dw (full 128 columns, fp32 in UB)
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=True)
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], tk_f32)
                    # dbeta += rowsum(tk * k), fp32 across both bk halves
                    for m in range(n_k):
                        c0 = m * ck
                        T.dual_copy(K[request, head, row0 : row0 + ck,
                                      c0 : c0 + ck], cc_dt, l2_cache_ctrl=_L2)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                tk = T.simd.vld(tk_f32[i, c0])
                                packed = T.simd.vld(cc_dt[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                kv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small[i, 0],
                                            T.simd.vmul(tk, kv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                            one, dist="ONEPT_B32", extent=1)

                    # G15 dAinv += dw k^T (fp32 over both bk halves)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(dw_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=False)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        beta_vec = T.simd.vld(beta_col[0])
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, da_l1)

                    # G17 X = Aw^T dAinv ; G18 dP = X Aw^T
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(da_l1[0:ck, 0:ck], right_nt[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dp1_l1)
                    T.copy(dp1_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(aw_l1[0:ck, 0:ck], right_t[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_t[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32),
                                             T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(cc_dt[i, 0], aa, m16,
                                        dist="NORM_B16", extent=64)
                    T.dual_copy(cc_dt, dg_l1)

                    # G19 kk = k k^T (fp32 over both bk halves)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32[i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small[i, 0])
                            T.simd.vsts(small[i, 0], T.simd.vmul(v, neg, m32), m32)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small[i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full),
                                        one, dist="ONEPT_B32", extent=1)

                    # G20/G21 dk += dG k + dG^T k
                    T.copy(dg_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                    T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], transpose_A=True,
                           clear_accum=False)

                    # dk -> GM (+ beta*tk), landed full then sliced in UB
                    T.dual_copy(acc_dk[0:ck, 0:dim_k], wide_f32)
                    for m in range(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                dk = T.simd.vld(wide_f32[i, c0])
                                tk = T.simd.vld(tk_f32[i, c0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16,
                                            dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt,
                                    DKO[request, head, row0 : row0 + ck,
                                        c0 : c0 + ck])

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL32")
                        v = T.simd.vld(dbeta_s[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp[0], aa, m16, dist="NORM_B16",
                                    extent=32)
                    T.copy(beta_tmp,
                           DBETA[request, head, row0 + gi : row0 + gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

@functools.lru_cache(maxsize=32)
def _stage3_dual_wide_vn3_b2(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """128x128 wide S3 horizontal Batch-2 (two independent chunk works per block).

    Explicit L1 reuse keeps the pair footprint <=384 KiB while the two lanes share
    landing buffers / vector regions so per-chunk cross-core flags stay ~16-18/15-17:
      - do_l1_{0,1} become dw_l1 after G06t/G02 finish with DO;
      - wdu_l1_{0,1} hold W for G01 then are overwritten with DVN for the main loop;
      - vn_l1_c (64x256) holds vn tiles, then dqk, then da/dp1/dg;
      - sp_l1/ds_l1 (128x256) interleave bv tiles and lanes as
        [L0bv0|L1bv0|L0bv1|L1bv1];
      - dt_c (half, 2*bv) dtype staging carries both lanes' 64-col tiles and is
        reused for Sp/dS/vn, dw, dqk, da/dp1/dg, the V tile in G14 and K tiles
        in G13b (no dedicated V/K UB staging).
    L0C is capped at 2x96 KiB = 192 KiB by deferring dM/dw and reusing 2 big +
    2 small accumulators per lane.  L1 = 368 KiB, L0C = 192 KiB, UB <= 175 KiB.
    """
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide S3 b2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
    half = ck // 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        BETA: T.Tensor((batch, heads, length), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        AW: T.Tensor((batch, heads, length, chunk), dtype),
        AU: T.Tensor((batch, heads, length, chunk), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # --- UB: 2-slot landings + row-packed dtype staging ---
            small_c = T.alloc_shared((2, half, ck), "float32")          # 16 KiB
            wide_f32_c = T.alloc_shared((2, half, dim_k), "float32")   # 32 KiB
            tk_f32_c = T.alloc_shared((2, half, dim_k), "float32")     # 32 KiB
            dt_c = T.alloc_shared((half, 2 * bv), dtype)               #  8 KiB
            dw_dt_c = T.alloc_shared((2, half, ck), dtype)             #  8 KiB
            beta_col_dt_0 = T.alloc_shared((ck,), dtype)
            beta_col_dt_1 = T.alloc_shared((ck,), dtype)
            beta_col_0 = T.alloc_shared((ck,), "float32")
            beta_col_1 = T.alloc_shared((ck,), "float32")
            beta_tmp_0 = T.alloc_shared((half,), dtype)
            beta_tmp_1 = T.alloc_shared((half,), dtype)
            dbeta_s_0 = T.alloc_shared((half,), "float32")
            dbeta_s_1 = T.alloc_shared((half,), "float32")
            # --- L1: per-lane inputs + paired combined buffers (total 368 KiB) ---
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)   # reused as dw_l1_0
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)   # reused as dw_l1_1
            v_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            v_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            wdu_l1_0 = T.alloc_l1((ck, dim_k), dtype)  # W then DVN
            wdu_l1_1 = T.alloc_l1((ck, dim_k), dtype)  # W then DVN
            aw_l1_0 = T.alloc_l1((ck, ck), dtype)
            aw_l1_1 = T.alloc_l1((ck, ck), dtype)
            awt_l1_0 = T.alloc_l1((ck, ck), dtype)
            awt_l1_1 = T.alloc_l1((ck, ck), dtype)
            aut_l1_0 = T.alloc_l1((ck, ck), dtype)
            aut_l1_1 = T.alloc_l1((ck, ck), dtype)
            sp_l1 = T.alloc_l1((dim_k, 4 * bv), dtype)
            ds_l1 = T.alloc_l1((dim_k, 4 * bv), dtype)
            vn_l1_c = T.alloc_l1((ck, 4 * bv), dtype)
            left_l0_0 = T.alloc_l0a((ck, MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((ck, MAD_K), dtype)
            left_t_0 = T.alloc_l0a((ck, ck), dtype)
            left_t_1 = T.alloc_l0a((ck, ck), dtype)
            right_nt_0 = T.alloc_l0b((ck, dim_k), dtype)
            right_nt_1 = T.alloc_l0b((ck, dim_k), dtype)
            right_t_0 = T.alloc_l0b((dim_k, bv), dtype)
            right_t_1 = T.alloc_l0b((dim_k, bv), dtype)
            # --- L0C: 2 big (64x128) + 2 small (64x64) per lane = 192 KiB ---
            big0_0 = T.alloc_l0c((ck, dim_k), "float32")  # dq then tk
            big0_1 = T.alloc_l0c((ck, dim_k), "float32")
            big1_0 = T.alloc_l0c((ck, dim_k), "float32")  # dk
            big1_1 = T.alloc_l0c((ck, dim_k), "float32")
            small0_0 = T.alloc_l0c((ck, ck), "float32")   # vn/tv/dM
            small0_1 = T.alloc_l0c((ck, ck), "float32")
            small1_0 = T.alloc_l0c((ck, ck), "float32")   # dAinv/X/dP/kk
            small1_1 = T.alloc_l0c((ck, ck), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, wide_f32_c, tk_f32_c,
                                dt_c, dw_dt_c,
                                beta_col_dt_0, beta_col_dt_1,
                                beta_col_0, beta_col_1, beta_tmp_0, beta_tmp_1,
                                dbeta_s_0, dbeta_s_1)})

            for pstep in T.serial(T.ceildiv(n_pairs, blocks)):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half

                    # ---------------- prologue: per-lane GM loads ----------------
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(V[req0, head0, row0_0:row0_0 + ck, :], v_l1_0, l2_cache_ctrl=_L2)
                    T.copy(W[req0, head0, row0_0:row0_0 + ck, :], wdu_l1_0, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], awt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req0, head0, row0_0:row0_0 + ck, :], aut_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], aw_l1_0, l2_cache_ctrl=_L2)
                    T.copy(BETA[req0, head0, row0_0:row0_0 + ck], beta_col_dt_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)
                    T.copy(V[req1, head1, row0_1:row0_1 + ck, :], v_l1_1, l2_cache_ctrl=_L2)
                    T.copy(W[req1, head1, row0_1:row0_1 + ck, :], wdu_l1_1, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], awt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req1, head1, row0_1:row0_1 + ck, :], aut_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], aw_l1_1, l2_cache_ctrl=_L2)
                    T.copy(BETA[req1, head1, row0_1:row0_1 + ck], beta_col_dt_1, l2_cache_ctrl=_L2)

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_0[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_0[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_0[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp_0[i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_0[i], zero32, one32, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_1[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_1[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_1[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp_1[i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_1[i], zero32, one32, dist="ONEPT_B32", extent=1)

                    # ---------------- Sp / dS cast and paired L1 upload ----------------
                    for bv_i in T.serial(n_bv):
                        j0 = bv_i * bv
                        pair_j0 = bv_i * (2 * bv)
                        for bk in T.serial(n_k):
                            b0 = bk * ck
                            T.dual_copy(S[req0, head0, ci0, b0:b0 + ck, j0:j0 + bv], small_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                            T.dual_copy(S[req1, head1, ci1, b0:b0 + ck, j0:j0 + bv], small_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(small_c[0, i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                                for i in T.serial(half):
                                    v = T.simd.vld(small_c[1, i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                            T.dual_copy(dt_c, sp_l1[b0:b0 + ck, pair_j0:pair_j0 + 2 * bv])
                            T.dual_copy(DS[req0, head0, ci0, b0:b0 + ck, j0:j0 + bv], small_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                            T.dual_copy(DS[req1, head1, ci1, b0:b0 + ck, j0:j0 + bv], small_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                            with T.SimdVF():
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(small_c[0, i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                                for i in T.serial(half):
                                    v = T.simd.vld(small_c[1, i, 0])
                                    o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                            T.dual_copy(dt_c, ds_l1[b0:b0 + ck, pair_j0:pair_j0 + 2 * bv])

                    # ---------------- G01 vn = u - w Sp (paired bv) ----------------
                    for bv_i in T.serial(n_bv):
                        j0 = bv_i * bv
                        pair_j0 = bv_i * (2 * bv)
                        T.dual_copy(U[req0, head0, row0_0:row0_0 + ck, j0:j0 + bv], dt_c[0:half, 0 * bv:1 * bv], l2_cache_ctrl=_L2)
                        T.dual_copy(U[req1, head1, row0_1:row0_1 + ck, j0:j0 + bv], dt_c[0:half, 1 * bv:2 * bv], l2_cache_ctrl=_L2)
                        for mad in T.serial(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(wdu_l1_0[0:ck, c0:c0 + MAD_K], left_l0_0[0:ck, 0:MAD_K])
                            T.copy(sp_l1[c0:c0 + MAD_K, pair_j0 + 0 * bv:pair_j0 + 1 * bv], right_nt_0[0:MAD_K, 0:bv])
                            T.gemm(left_l0_0[0:ck, 0:MAD_K], right_nt_0[0:MAD_K, 0:bv], small0_0[0:ck, 0:bv], clear_accum=(mad == 0))
                            T.copy(wdu_l1_1[0:ck, c0:c0 + MAD_K], left_l0_1[0:ck, 0:MAD_K])
                            T.copy(sp_l1[c0:c0 + MAD_K, pair_j0 + 1 * bv:pair_j0 + 2 * bv], right_nt_1[0:MAD_K, 0:bv])
                            T.gemm(left_l0_1[0:ck, 0:MAD_K], right_nt_1[0:MAD_K, 0:bv], small0_1[0:ck, 0:bv], clear_accum=(mad == 0))
                        T.dual_copy(small0_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                        T.dual_copy(small0_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[0, i, 0])
                                packed = T.simd.vld(dt_c[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                uv, _ = T.simd.vintlv(a0, a1)
                                p = T.simd.vsub(uv, v, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[1, i, 0])
                                packed = T.simd.vld(dt_c[i, bv])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                uv, _ = T.simd.vintlv(a0, a1)
                                p = T.simd.vsub(uv, v, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(dt_c, vn_l1_c[0:ck, pair_j0:pair_j0 + 2 * bv])
                    T.copy(DVN[req0, head0, ci0, :, :], wdu_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DVN[req1, head1, ci1, :, :], wdu_l1_1, l2_cache_ctrl=_L2)

                    # ---------------- main loop: dq / dk / dAinv / dv+dbeta ----------------
                    for bv_i in T.serial(n_bv):
                        j0 = bv_i * bv
                        pair_j0 = bv_i * (2 * bv)
                        T.dual_copy(V[req0, head0, row0_0:row0_0 + ck, j0:j0 + bv], dw_dt_c[0, 0:half, 0:bv], l2_cache_ctrl=_L2)
                        T.dual_copy(V[req1, head1, row0_1:row0_1 + ck, j0:j0 + bv], dw_dt_c[1, 0:half, 0:bv], l2_cache_ctrl=_L2)
                        T.copy(do_l1_0[0:ck, j0:j0 + bv], left_l0_0[0:ck, 0:bv])
                        T.copy(sp_l1[0:dim_k, pair_j0 + 0 * bv:pair_j0 + 1 * bv], right_t_0[0:dim_k, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv], big0_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(do_l1_1[0:ck, j0:j0 + bv], left_l0_1[0:ck, 0:bv])
                        T.copy(sp_l1[0:dim_k, pair_j0 + 1 * bv:pair_j0 + 2 * bv], right_t_1[0:dim_k, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv], big0_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(vn_l1_c[0:ck, pair_j0 + 0 * bv:pair_j0 + 1 * bv], left_l0_0[0:ck, 0:bv])
                        T.copy(ds_l1[0:dim_k, pair_j0 + 0 * bv:pair_j0 + 1 * bv], right_t_0[0:dim_k, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv], big1_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(vn_l1_c[0:ck, pair_j0 + 1 * bv:pair_j0 + 2 * bv], left_l0_1[0:ck, 0:bv])
                        T.copy(ds_l1[0:dim_k, pair_j0 + 1 * bv:pair_j0 + 2 * bv], right_t_1[0:dim_k, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv], big1_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(wdu_l1_0[0:ck, j0:j0 + bv], left_l0_0[0:ck, 0:bv])
                        T.copy(v_l1_0[0:ck, j0:j0 + bv], right_t_0[0:ck, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv], small1_0[0:ck, 0:ck], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(wdu_l1_1[0:ck, j0:j0 + bv], left_l0_1[0:ck, 0:bv])
                        T.copy(v_l1_1[0:ck, j0:j0 + bv], right_t_1[0:ck, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv], small1_1[0:ck, 0:ck], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(aut_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                        T.copy(wdu_l1_0[0:ck, j0:j0 + bv], right_nt_0[0:ck, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:bv], small0_0[0:ck, 0:bv], clear_accum=True)
                        T.copy(aut_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                        T.copy(wdu_l1_1[0:ck, j0:j0 + bv], right_nt_1[0:ck, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:bv], small0_1[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(small0_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                        T.dual_copy(small0_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[0, i, 0])
                                bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                                p = T.simd.vmul(v, bb, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[1, i, 0])
                                bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                                p = T.simd.vmul(v, bb, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(dt_c[0:half, 0:bv], DVO[req0, head0, row0_0:row0_0 + ck, j0:j0 + bv])
                        if total_works % 2 == 0:
                            T.dual_copy(dt_c[0:half, bv:2 * bv], DVO[req1, head1, row0_1:row0_1 + ck, j0:j0 + bv])
                        else:
                            if (pair * 2 + 1) < total_works:
                                T.dual_copy(dt_c[0:half, bv:2 * bv], DVO[req1, head1, row0_1:row0_1 + ck, j0:j0 + bv])
                        # dbeta += rowsum(tv * v) using dw_dt_c slots (free until G11)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[0, i, 0])
                                packed = T.simd.vld(dw_dt_c[0, i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                vv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, vv, m32), m32)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[1, i, 0])
                                packed = T.simd.vld(dw_dt_c[1, i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                vv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, vv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[0, i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[1, i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)

                    # ---------------- G06t dM = do vn^T (deferred, reuses small0) ----------------
                    for bv_i in T.serial(n_bv):
                        j0 = bv_i * bv
                        pair_j0 = bv_i * (2 * bv)
                        T.copy(do_l1_0[0:ck, j0:j0 + bv], left_l0_0[0:ck, 0:bv])
                        T.copy(vn_l1_c[0:ck, pair_j0 + 0 * bv:pair_j0 + 1 * bv], right_t_0[0:ck, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv], small0_0[0:ck, 0:ck], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(do_l1_1[0:ck, j0:j0 + bv], left_l0_1[0:ck, 0:bv])
                        T.copy(vn_l1_c[0:ck, pair_j0 + 1 * bv:pair_j0 + 2 * bv], right_t_1[0:ck, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv], small0_1[0:ck, 0:ck], transpose_B=True, clear_accum=(bv_i == 0))
                    T.dual_copy(small0_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(small0_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                    # overwrite vn_l1_c cols 0:128 with paired dqk [L0|L1]
                    T.dual_copy(dt_c, vn_l1_c[0:ck, 0:2 * ck])

                    # ---------------- G07/G08 dq += dqk k ; dk += dqk^T q ----------------
                    T.copy(vn_l1_c[0:ck, 0 * ck:1 * ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k], big0_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(vn_l1_c[0:ck, 1 * ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k], big0_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(q_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.copy(vn_l1_c[0:ck, 0 * ck:1 * ck], left_t_0[0:ck, 0:ck])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k], big1_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(q_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.copy(vn_l1_c[0:ck, 1 * ck:2 * ck], left_t_1[0:ck, 0:ck])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k], big1_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.dual_copy(big0_0[0:ck, 0:dim_k], wide_f32_c[0, 0:half, 0:dim_k])
                    T.dual_copy(big0_1[0:ck, 0:dim_k], wide_f32_c[1, 0:half, 0:dim_k])
                    for m in T.serial(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32_c[0, i, c0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32_c[1, i, c0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(dt_c[0:half, 0:ck], DQ[req0, head0, row0_0:row0_0 + ck, c0:c0 + ck])
                        if total_works % 2 == 0:
                            T.dual_copy(dt_c[0:half, ck:2 * ck], DQ[req1, head1, row0_1:row0_1 + ck, c0:c0 + ck])
                        else:
                            if (pair * 2 + 1) < total_works:
                                T.dual_copy(dt_c[0:half, ck:2 * ck], DQ[req1, head1, row0_1:row0_1 + ck, c0:c0 + ck])

                    # ---------------- G11 dw = du Sp^T (deferred into big0) ----------------
                    for bv_i in T.serial(n_bv):
                        j0 = bv_i * bv
                        pair_j0 = bv_i * (2 * bv)
                        T.copy(wdu_l1_0[0:ck, j0:j0 + bv], left_l0_0[0:ck, 0:bv])
                        T.copy(sp_l1[0:dim_k, pair_j0 + 0 * bv:pair_j0 + 1 * bv], right_t_0[0:dim_k, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv], big0_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                        T.copy(wdu_l1_1[0:ck, j0:j0 + bv], left_l0_1[0:ck, 0:bv])
                        T.copy(sp_l1[0:dim_k, pair_j0 + 1 * bv:pair_j0 + 2 * bv], right_t_1[0:dim_k, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv], big0_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
                    T.dual_copy(big0_0[0:ck, 0:dim_k], wide_f32_c[0, 0:half, 0:dim_k])
                    T.dual_copy(big0_1[0:ck, 0:dim_k], wide_f32_c[1, 0:half, 0:dim_k])
                    for m in T.serial(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32_c[0, i, c0])
                                p = T.simd.vmuls(v, T.float32(-1.0), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dw_dt_c[0, i, 0], aa, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half):
                                v = T.simd.vld(wide_f32_c[1, i, c0])
                                p = T.simd.vmuls(v, T.float32(-1.0), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dw_dt_c[1, i, 0], aa, m16, dist="NORM_B16", extent=64)
                        # dw upload from contiguous per-lane slots (nd2nz scatter assumes row stride=cols)
                        T.dual_copy(dw_dt_c[0, 0:half, 0:ck], do_l1_0[0:ck, c0:c0 + ck])
                        T.dual_copy(dw_dt_c[1, 0:half, 0:ck], do_l1_1[0:ck, c0:c0 + ck])

                    # ---------------- G13b tk = Aw^T dw (big0) + dbeta tk*k ----------------
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(do_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k], big0_0[0:ck, 0:dim_k], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(do_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k], big0_1[0:ck, 0:dim_k], clear_accum=True)
                    T.dual_copy(big0_0[0:ck, 0:dim_k], tk_f32_c[0, 0:half, 0:dim_k])
                    T.dual_copy(big0_1[0:ck, 0:dim_k], tk_f32_c[1, 0:half, 0:dim_k])
                    for m in T.serial(n_k):
                        c0 = m * ck
                        T.dual_copy(K[req0, head0, row0_0:row0_0 + ck, c0:c0 + ck], dw_dt_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                        T.dual_copy(K[req1, head1, row0_1:row0_1 + ck, c0:c0 + ck], dw_dt_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                tk = T.simd.vld(tk_f32_c[0, i, c0])
                                packed = T.simd.vld(dw_dt_c[0, i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                kv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small_c[0, i, 0], T.simd.vmul(tk, kv, m32), m32)
                            for i in T.serial(half):
                                tk = T.simd.vld(tk_f32_c[1, i, c0])
                                packed = T.simd.vld(dw_dt_c[1, i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                kv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small_c[1, i, 0], T.simd.vmul(tk, kv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[0, i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)
                            for i in T.serial(half):
                                v = T.simd.vld(small_c[1, i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)

                    # ---------------- G15 dAinv += dw k^T (small1 accumulates) ----------------
                    for mad in T.serial(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(do_l1_0[0:ck, c0:c0 + MAD_K], left_l0_0[0:ck, 0:MAD_K])
                        T.copy(k_l1_0[0:ck, c0:c0 + MAD_K], right_t_0[0:ck, 0:MAD_K])
                        T.gemm(left_l0_0[0:ck, 0:MAD_K], right_t_0[0:ck, 0:MAD_K], small1_0[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                        T.copy(do_l1_1[0:ck, c0:c0 + MAD_K], left_l0_1[0:ck, 0:MAD_K])
                        T.copy(k_l1_1[0:ck, c0:c0 + MAD_K], right_t_1[0:ck, 0:MAD_K])
                        T.gemm(left_l0_1[0:ck, 0:MAD_K], right_t_1[0:ck, 0:MAD_K], small1_1[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                    T.dual_copy(small1_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(small1_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        bvec0 = T.simd.vld(beta_col_0[0])
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            p = T.simd.vmul(v, bvec0, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        bvec1 = T.simd.vld(beta_col_1[0])
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            p = T.simd.vmul(v, bvec1, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(dt_c, vn_l1_c[0:ck, 0:2 * ck])

                    # ---------------- G17 X = Aw^T da (small1) -> dp1 in vn_l1_c cols 128:256 ----------------
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(vn_l1_c[0:ck, 0 * ck:1 * ck], right_nt_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:ck], small1_0[0:ck, 0:ck], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(vn_l1_c[0:ck, 1 * ck:2 * ck], right_nt_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:ck], small1_1[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(small1_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(small1_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(dt_c, vn_l1_c[0:ck, 2 * ck:4 * ck])

                    # ---------------- G18 dP = X Aw^T (small1) -> dg in vn_l1_c cols 0:128 ----------------
                    T.copy(vn_l1_c[0:ck, 2 * ck + 0 * ck:2 * ck + 1 * ck], left_l0_0[0:ck, 0:ck])
                    T.copy(aw_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck], small1_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(vn_l1_c[0:ck, 2 * ck + 1 * ck:2 * ck + 2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(aw_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck], small1_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(small1_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(small1_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(dt_c, vn_l1_c[0:ck, 0:2 * ck])

                    # ---------------- G19 kk = k k^T (small1) + dbeta ----------------
                    for mad in T.serial(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1_0[0:ck, c0:c0 + MAD_K], left_l0_0[0:ck, 0:MAD_K])
                        T.copy(k_l1_0[0:ck, c0:c0 + MAD_K], right_t_0[0:ck, 0:MAD_K])
                        T.gemm(left_l0_0[0:ck, 0:MAD_K], right_t_0[0:ck, 0:MAD_K], small1_0[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                        T.copy(k_l1_1[0:ck, c0:c0 + MAD_K], left_l0_1[0:ck, 0:MAD_K])
                        T.copy(k_l1_1[0:ck, c0:c0 + MAD_K], right_t_1[0:ck, 0:MAD_K])
                        T.gemm(left_l0_1[0:ck, 0:MAD_K], right_t_1[0:ck, 0:MAD_K], small1_1[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    # dP persists in small_c; land kk into the free wide_f32_c slice
                    T.dual_copy(small1_0[0:ck, 0:ck], wide_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(small1_1[0:ck, 0:ck], wide_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            dp = T.simd.vld(small_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(wide_f32_c[0, i, 0])
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, neg, m32), m32)
                        for i in T.serial(half):
                            dp = T.simd.vld(small_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(wide_f32_c[1, i, 0])
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, neg, m32), m32)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one, dist="ONEPT_B32", extent=1)

                    # ---------------- G20/G21 dk += dG k + dG^T k ----------------
                    T.copy(vn_l1_c[0:ck, 0 * ck:1 * ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k], big1_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(vn_l1_c[0:ck, 1 * ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k], big1_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(vn_l1_c[0:ck, 0 * ck:1 * ck], left_t_0[0:ck, 0:ck])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k], big1_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(vn_l1_c[0:ck, 1 * ck:2 * ck], left_t_1[0:ck, 0:ck])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k], big1_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.dual_copy(big1_0[0:ck, 0:dim_k], wide_f32_c[0, 0:half, 0:dim_k])
                    T.dual_copy(big1_1[0:ck, 0:dim_k], wide_f32_c[1, 0:half, 0:dim_k])
                    for m in T.serial(n_k):
                        c0 = m * ck
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                dk = T.simd.vld(wide_f32_c[0, i, c0])
                                tk = T.simd.vld(tk_f32_c[0, i, c0])
                                bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                                p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half):
                                dk = T.simd.vld(wide_f32_c[1, i, c0])
                                tk = T.simd.vld(tk_f32_c[1, i, c0])
                                bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                                p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(dt_c[i, bv], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(dt_c[0:half, 0:ck], DKO[req0, head0, row0_0:row0_0 + ck, c0:c0 + ck])
                        if total_works % 2 == 0:
                            T.dual_copy(dt_c[0:half, ck:2 * ck], DKO[req1, head1, row0_1:row0_1 + ck, c0:c0 + ck])
                        else:
                            if (pair * 2 + 1) < total_works:
                                T.dual_copy(dt_c[0:half, ck:2 * ck], DKO[req1, head1, row0_1:row0_1 + ck, c0:c0 + ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL32")
                        v = T.simd.vld(dbeta_s_0[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp_0[0], aa, m16, dist="NORM_B16", extent=32)
                        v = T.simd.vld(dbeta_s_1[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp_1[0], aa, m16, dist="NORM_B16", extent=32)
                    T.copy(beta_tmp_0, DBETA[req0, head0, row0_0 + gi:row0_0 + gi + half])
                    if total_works % 2 == 0:
                        T.copy(beta_tmp_1, DBETA[req1, head1, row0_1 + gi:row0_1 + gi + half])
                    else:
                        if (pair * 2 + 1) < total_works:
                            T.copy(beta_tmp_1, DBETA[req1, head1, row0_1 + gi:row0_1 + gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
@functools.lru_cache(maxsize=32)
def _stage2_wide_bv(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide bv Stage 2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    nc = length // chunk
    works = batch * heads * 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    half_k = dim_k // 2
    half_c = ck // 2

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            bh = bx // 2
            j0 = (bx % 2) * bv
            request, head = bh // heads, bh % heads
            ds = T.alloc_shared((half_k, bv), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    T.simd.vsts(ds[i, 0], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                T.copy(MT[request, head, ci, :, :], mt_l1, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[request, head, ci, :, j0 : j0 + bv])

                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(ds_dt, ds_col_l1)

                # dvn[:, bv] = Mt do[:, bv] + sum_bk k[:, bk] dS[bk, bv]
                T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                T.copy(do_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                       acc_v[0:ck, 0:bv], clear_accum=True)
                for mad in range(dk_mad):
                    c0 = mad * MAD_K
                    T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                    T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                    T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=False)
                T.dual_copy(acc_v[0:ck, 0:bv], small)
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_c):
                        v = T.simd.vld(small[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(du_ub, DVN[request, head, ci, :, j0 : j0 + bv])
                T.dual_copy(du_ub, du_l1)

                # dS[:, bv] -= w^T dvn[:, bv], then += qdo
                T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                T.dual_copy(QDO[request, head, ci, :, j0 : j0 + bv], ds_land, l2_cache_ctrl=_L2)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vadd(v, s, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage1_dual_wide_vn3_b2_md1(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """128x128 wide S1 v3 horizontal Batch-2 (Mt + qdo, global pair grid)."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 1 b2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
    half = ck // 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MD: T.Tensor((batch * heads * nc, ck, dim_v), "float32"),
        QDO: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            small_c = T.alloc_shared((2, half, ck), "float32")
            s_land_c = T.alloc_shared((2, half, ck), "float32")
            mt0_ub = T.alloc_shared((half, ck), dtype)
            mt1_ub = T.alloc_shared((half, ck), dtype)
            md_land_0 = T.alloc_shared((half, bv), "float32")
            md_land_1 = T.alloc_shared((half, bv), "float32")
            md_out_0 = T.alloc_shared((half, bv), "float32")
            md_out_1 = T.alloc_shared((half, bv), "float32")
            mt_l1_0 = T.alloc_l1((ck, ck), dtype)
            mt_l1_1 = T.alloc_l1((ck, ck), dtype)
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1_0 = T.alloc_l1((dim_k, ck), dtype)
            qt_l1_1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0_0 = T.alloc_l0a((ck, MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((ck, MAD_K), dtype)
            right_nt_0 = T.alloc_l0b((MAD_K, ck), dtype)
            right_nt_1 = T.alloc_l0b((MAD_K, ck), dtype)
            right_t_0 = T.alloc_l0b((ck, MAD_K), dtype)
            right_t_1 = T.alloc_l0b((ck, MAD_K), dtype)
            acc_cc_0 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_1 = T.alloc_l0c((ck, ck), "float32")
            acc_ds_0 = T.alloc_l0c((MAD_K, bv), "float32")
            acc_ds_1 = T.alloc_l0c((MAD_K, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, s_land_c, mt0_ub, mt1_ub, md_land_0, md_land_1, md_out_0, md_out_1)})

            for pstep in T.serial(T.ceildiv(n_pairs, blocks)):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], qt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], qt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)

                    # G04 Mt = triu(k q^T): K=128 in 2x64; pairs of lanes
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1_0[0:ck, c0:c0 + MAD_K], left_l0_0[0:ck, 0:MAD_K])
                        T.copy(q_l1_0[0:ck, c0:c0 + MAD_K], right_t_0[0:ck, 0:MAD_K])
                        T.gemm(left_l0_0[0:ck, 0:MAD_K], right_t_0[0:ck, 0:MAD_K],
                               acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                        T.copy(k_l1_1[0:ck, c0:c0 + MAD_K], left_l0_1[0:ck, 0:MAD_K])
                        T.copy(q_l1_1[0:ck, c0:c0 + MAD_K], right_t_1[0:ck, 0:MAD_K])
                        T.gemm(left_l0_1[0:ck, 0:MAD_K], right_t_1[0:ck, 0:MAD_K],
                               acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt0_ub[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt1_ub[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(mt0_ub, mt_l1_0)
                    T.dual_copy(mt1_ub, mt_l1_1)
                    # MD = MT @ DO (64x64x128): two 64-wide N tiles
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        T.copy(mt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:MAD_K])
                        T.copy(do_l1_0[0:ck, j0:j0 + bv], right_nt_0[0:ck, 0:bv])
                        T.gemm(left_l0_0[0:ck, 0:MAD_K], right_nt_0[0:ck, 0:bv],
                               acc_cc_0[0:ck, 0:ck], clear_accum=True)
                        T.copy(mt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:MAD_K])
                        T.copy(do_l1_1[0:ck, j0:j0 + bv], right_nt_1[0:ck, 0:bv])
                        T.gemm(left_l0_1[0:ck, 0:MAD_K], right_nt_1[0:ck, 0:bv],
                               acc_cc_1[0:ck, 0:ck], clear_accum=True)
                        T.dual_copy(acc_cc_0[0:ck, 0:ck], md_land_0)
                        T.dual_copy(acc_cc_1[0:ck, 0:ck], md_land_1)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                T.simd.vsts(md_out_0[i, 0], T.simd.vld(md_land_0[i, 0]), m32)
                            for i in T.serial(half):
                                T.simd.vsts(md_out_1[i, 0], T.simd.vld(md_land_1[i, 0]), m32)
                        T.dual_copy(md_out_0, MD[work0, 0:ck, j0:j0 + bv])
                        if total_works % 2 == 0:
                            T.dual_copy(md_out_1, MD[work1, 0:ck, j0:j0 + bv])
                        else:
                            if (pair * 2 + 1) < total_works:
                                T.dual_copy(md_out_1, MD[work1, 0:ck, j0:j0 + bv])

                    # G03 qdo[bk,bv] = q[:,bk]^T do[:,bv]
                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        for bk in range(n_k):
                            b0 = bk * MAD_K
                            T.copy(qt_l1_0[b0:b0 + MAD_K, 0:ck], left_l0_0[0:MAD_K, 0:ck])
                            T.copy(do_l1_0[0:ck, j0:j0 + bv], right_nt_0[0:ck, 0:bv])
                            T.gemm(left_l0_0[0:MAD_K, 0:ck], right_nt_0[0:ck, 0:bv],
                                   acc_ds_0[0:MAD_K, 0:bv], clear_accum=True)
                            T.copy(qt_l1_1[b0:b0 + MAD_K, 0:ck], left_l0_1[0:MAD_K, 0:ck])
                            T.copy(do_l1_1[0:ck, j0:j0 + bv], right_nt_1[0:ck, 0:bv])
                            T.gemm(left_l0_1[0:MAD_K, 0:ck], right_nt_1[0:ck, 0:bv],
                                   acc_ds_1[0:MAD_K, 0:bv], clear_accum=True)
                            T.dual_copy(acc_ds_0[0:MAD_K, 0:bv], s_land_c[0, 0:half, 0:bv])
                            T.dual_copy(acc_ds_1[0:MAD_K, 0:bv], s_land_c[1, 0:half, 0:bv])
                            T.copy(s_land_c[0, 0:half, 0:bv],
                                   QDO[work0, b0 + gi:b0 + gi + half, j0:j0 + bv])
                            if total_works % 2 == 0:
                                T.copy(s_land_c[1, 0:half, 0:bv],
                                       QDO[work1, b0 + gi:b0 + gi + half, j0:j0 + bv])
                            else:
                                if (pair * 2 + 1) < total_works:
                                    T.copy(s_land_c[1, 0:half, 0:bv],
                                           QDO[work1, b0 + gi:b0 + gi + half, j0:j0 + bv])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_dual_wide_md1(batch, heads, length, dim_k, dim_v, chunk, dtype):
    """Serial dS walk for 128 x 128, full fp32 dS in UB (32 KiB per AIV)."""
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide Stage 2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch * heads * nc, ck, dim_v), "float32"),
        QDO: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch * heads * nc, ck, dim_v), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            md_ub = T.alloc_shared((half_c, bv), "float32")
            qdo_ub = T.alloc_shared((half_k, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small, md_ub, qdo_ub)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    for bv_i in range(n_bv):
                        T.simd.vsts(ds[i, bv_i * bv], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                work = bx * nc + ci
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[work, 0:dim_k, 0:dim_v])

                for bv_i in range(n_bv):
                    j0 = bv_i * bv
                    T.dual_copy(MD[work, 0:ck, j0:j0 + bv], md_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(QDO[work, 0:dim_k, j0:j0 + bv], qdo_ub, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16",
                                        extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)

                    # dvn[:, bv] = MD[:, bv] + sum_bk k[:, bk] dS[bk, bv]
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K],
                               left_l0[0:ck, 0:MAD_K])
                        T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv],
                               right_nt[0:MAD_K, 0:bv])
                        T.gemm(left_l0[0:ck, 0:MAD_K],
                               right_nt[0:MAD_K, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_c):
                            m = T.simd.vld(md_ub[i, 0])
                            s = T.simd.vld(small[i, 0])
                            p = T.simd.vadd(m, s, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16",
                                        extent=64)
                    T.dual_copy(du_ub,
                                DVN[work, 0:ck, j0 : j0 + bv])
                    T.dual_copy(du_ub, du_l1)

                    # dS[bk, bv] -= w[:, bk]^T dvn[:, bv]
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            s = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, j0], T.simd.vsub(v, s, m32), m32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, j0])
                            s = T.simd.vld(qdo_ub[i, 0])
                            T.simd.vsts(ds[i, j0], T.simd.vadd(v, s, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_wide_bv_md1(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = wide_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("wide bv Stage 2 only serves chunk=64, dim_k=dim_v=128")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    nc = length // chunk
    works = batch * heads * 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    half_k = dim_k // 2
    half_c = ck // 2

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch * heads * nc, ck, dim_v), "float32"),
        QDO: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch * heads * nc, ck, dim_v), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            bh = bx // 2
            j0 = (bx % 2) * bv
            request, head = bh // heads, bh % heads
            ds = T.alloc_shared((half_k, bv), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            md_ub = T.alloc_shared((half_c, bv), "float32")
            qdo_ub = T.alloc_shared((half_k, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small, md_ub, qdo_ub)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    T.simd.vsts(ds[i, 0], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                work = bh * nc + ci
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.dual_copy(MD[work, 0:ck, j0:j0 + bv], md_ub, l2_cache_ctrl=_L2)
                T.dual_copy(QDO[work, 0:dim_k, j0:j0 + bv], qdo_ub, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[work, 0:dim_k, j0 : j0 + bv])

                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(ds_dt, ds_col_l1)

                # dvn[:, bv] = MD[:, bv] + sum_bk k[:, bk] dS[bk, bv]
                for mad in range(dk_mad):
                    c0 = mad * MAD_K
                    T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                    T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                    T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                T.dual_copy(acc_v[0:ck, 0:bv], small)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_c):
                        m = T.simd.vld(md_ub[i, 0])
                        s = T.simd.vld(small[i, 0])
                        p = T.simd.vadd(m, s, m32)
                        o = T.simd.vcvt(p, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(du_ub, DVN[work, 0:ck, j0 : j0 + bv])
                T.dual_copy(du_ub, du_l1)

                # dS[:, bv] -= w^T dvn[:, bv], then += qdo
                T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(qdo_ub[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vadd(v, s, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



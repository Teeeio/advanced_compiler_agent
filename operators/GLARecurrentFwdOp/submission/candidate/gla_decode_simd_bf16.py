"""Copy-on-write bf16-row path for the GLA decode SIMD body (new gate ``TILEOPS_GLA_BF16``).

New file only; the delivered ``gla_decode.py``, ``gla_decode_simd.py`` and the
L2 / split / async variants are not modified.

Why
---
The delivered fp32 row SimdVF issues exactly 16 vector instructions per 128-element
state row (verified in the generated C++): 1 ``vlds_norm`` (state), 2 ``vcvt`` widen
(even/odd -> fp32x64), 3 ``vlds_brc_elem`` (decay/k/q), 2 ``vmul`` + 2 ``vmadd`` +
2 ``vmula``, 2 ``vcvt`` narrow, 1 ``vor``, 1 ``vsts_norm``.  Every one of those scales
with the number of rows (arithmetic 6, conversions 5, scalar broadcasts 3, memory 2),
so processing two rows side by side is 2 x 16 = 32 instructions -- there is no per-row
amortisation to win.  ``vld2(DINTLV_B16)`` reads 256 bf16 as one even/odd pair but its
deinterleave is over the full 256-element span, not the 128-element row boundary, so it
cannot feed the two rows' even/odd halves; ``vcvt`` has no in-place merging form, so
the narrow ``vor`` cannot be dropped.  16 instructions/row is the floor while the state
is held in fp32.

This body instead keeps the *state update* in the input dtype.  The state is stored as
16-bit anyway (write-once per call), so

    s_new = dtype(s * decay_dtype + dtype(k * v))

is a single 128-lane vector step (``vmul`` + ``vmadd`` with ``BRC_B16`` broadcasts),
stored straight back with one ``vsts``; the readout widens that just-computed state
register to two fp32x64 halves (2 ``vcvt``) for the fp32 accumulate (2 ``vmula``).
Per row: 1 vld + 2 BRC_B16 + 1 BRC_B32 + 1 vmul + 1 vmadd + 1 vsts + 2 vcvt + 2 vmula
= 11 vector instructions (31% fewer than 16).  The per-head prep VF no longer widens
k/v at all (``k_raw`` is broadcast as dtype, ``v_raw`` is loaded as one dtype vector)
and stores decay as dtype.

Precision
---------
NewState is **not** bit-identical to the delivered fp32 body: decay, ``k*v`` and
``s*decay + n`` each round once to the input dtype, so NewState can differ from the
reference (computed in fp32, then cast) by up to one bf16 ulp.  The readout is still
fp32 and read from the rounded state, so ``o`` only inherits that rounding (measured
o_max_abs ~1.2e-4 on the manifest inputs; manifest tolerance is 0.003).  This is the
documented trade for 11 vs 16 instructions per row; the state load policy and the
NewState store ``l2_cache_ctrl`` remain parameters exactly as in the L2 variant.
"""

import functools

import tilelang
import tilelang.ascend.language as T

# GM->UB cache policy for the recurrent state (read once per call, never reused).
_STATE_L2 = "notalloc_clean"

# Rows unrolled per iteration.
_UNROLL = 2


def _align_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def ub_bytes(dim_k, dim_v, dtype, works):
    """Peak UB of the bf16-row SIMD body: one ring slot when flat, three when persistent."""
    slots = 1 if works <= 56 else 3
    width = 4 if dtype == "float32" else 2
    dv_pad = _align_up(dim_v, 32)
    per_slot = (dim_k * dv_pad * width   # state
                + dim_k * width          # decay (dtype, natural order)
                + 3 * dim_k * width      # q/k/g raw
                + 2 * dv_pad * width     # v/o raw
                + dim_k * 4)             # q32 (deinterleaved fp32)
    return slots * per_slot


@functools.lru_cache(maxsize=64)
def _decode_simd(batch, heads, dim_k, dim_v, scale, dtype, unroll, store_l2=0):
    assert dim_v == 128 and dim_k == 128, "the SIMD body is specialised to 128x128"
    assert dim_k % unroll == 0, "the row loop must tile dim_k exactly"
    assert dtype in ("bfloat16", "float16"), "the bf16-row body is 16-bit only"
    dv_pad = _align_up(dim_v, 32)
    works = batch * heads
    blocks = min(works, 56)
    steps = (works + blocks - 1) // blocks
    nslot = 1 if works <= 56 else 3
    vdtype = dtype + "x128"

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, dim_k), dtype),
        K: T.Tensor((batch, heads, dim_k), dtype),
        V: T.Tensor((batch, heads, dim_v), dtype),
        Gk: T.Tensor((batch, heads, dim_k), dtype),
        State: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        O: T.Tensor((batch, heads, dim_v), dtype),
        NewState: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            state_ub = T.alloc_shared((nslot, dim_k, dv_pad), dtype)
            decay16 = T.alloc_shared((nslot, dim_k), dtype)
            q32 = T.alloc_shared((nslot, dim_k), "float32")
            q_raw = T.alloc_shared((nslot, dim_k), dtype)
            k_raw = T.alloc_shared((nslot, dim_k), dtype)
            g_raw = T.alloc_shared((nslot, dim_k), dtype)
            v_raw = T.alloc_shared((nslot, dv_pad), dtype)
            o_raw = T.alloc_shared((nslot, dv_pad), dtype)

            # ---- prologue: first two units ----
            head0 = bx % heads
            req0 = bx // heads
            T.copy(Q[req0, head0, :], q_raw[0, :])
            T.copy(K[req0, head0, :], k_raw[0, :])
            T.copy(Gk[req0, head0, :], g_raw[0, :])
            T.copy(V[req0, head0, :], v_raw[0, :])
            T.copy(State[req0, head0, :, :], state_ub[0, :, :],
                   l2_cache_ctrl=_STATE_L2)
            T.ascend_set_flag("MTE2_V", 0)

            u1 = blocks + bx
            if u1 < works:
                head1 = u1 % heads
                req1 = u1 // heads
                T.copy(Q[req1, head1, :], q_raw[1, :])
                T.copy(K[req1, head1, :], k_raw[1, :])
                T.copy(Gk[req1, head1, :], g_raw[1, :])
                T.copy(V[req1, head1, :], v_raw[1, :])
                T.copy(State[req1, head1, :, :], state_ub[1, :, :],
                       l2_cache_ctrl=_STATE_L2)
                T.ascend_set_flag("MTE2_V", 1)

            for step in T.serial(steps):
                work = step * blocks + bx
                if work < works:
                    cur = step % nslot
                    T.ascend_wait_flag("MTE2_V", cur)
                    head = work % heads
                    request = work // heads

                    # ---- decay -> dtype (natural order) + widen q, once per head ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16)
                        gp = T.simd.vld(g_raw[cur, 0])
                        ge = T.simd.vcvt(gp, "float32", part=0)
                        go = T.simd.vcvt(gp, "float32", part=1)
                        dlo = T.simd.vexp(ge, m32)
                        dhi = T.simd.vexp(go, m32)
                        db0 = T.simd.vcvt(dlo, dtype, part=0, sat=False)
                        db1 = T.simd.vcvt(dhi, dtype, part=1, sat=False)
                        dm = T.simd.vor(T.reinterpret(db0, "uint16x128"),
                                        T.reinterpret(db1, "uint16x128"), m16)
                        T.simd.vsts(decay16[cur, 0],
                                    T.reinterpret(dm, vdtype), m16)
                        qp = T.simd.vld(q_raw[cur, 0])
                        T.simd.vsts(q32[cur, 0],
                                    T.simd.vcvt(qp, "float32", part=0), m32)
                        T.simd.vsts(q32[cur, 64],
                                    T.simd.vcvt(qp, "float32", part=1), m32)
                    T.ascend_set_flag("V_S", 3)
                    T.ascend_wait_flag("V_S", 3)

                    # ---- rows: bf16 update (2 ALU) + fp32 readout (4), 11 instr ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16)
                        vf = T.simd.vld(v_raw[cur, 0])
                        acc_e = T.simd.alloc_local(1, "float32")
                        acc_o = T.simd.alloc_local(1, "float32")
                        acc_e[0] = T.simd.vdup(T.float32(0.0), "float32")
                        acc_o[0] = T.simd.vdup(T.float32(0.0), "float32")
                        srow = T.simd.alloc_local(1, dtype)
                        nrow = T.simd.alloc_local(1, dtype)
                        for base in range(0, dim_k, unroll):
                            for j in T.Unroll(0, unroll, 1, explicit=True):
                                dk = base + j
                                # q32 is stored even/odd deinterleaved:
                                # index (dk>>1)+(dk&1)*64.
                                idx = (dk >> 1) + (dk & 1) * 64
                                srow[0] = T.simd.vld(state_ub[cur, dk, 0])
                                dvec = T.simd.vld(decay16[cur, dk],
                                                  dist="BRC_B16")
                                kvec = T.simd.vld(k_raw[cur, dk],
                                                  dist="BRC_B16")
                                qvec = T.simd.vld(q32[cur, idx],
                                                  dist="BRC_B32")
                                nrow[0] = T.simd.vmul(vf, kvec, m16)
                                T.simd.vmadd(srow[0], dvec, nrow[0], m16)
                                T.simd.vsts(state_ub[cur, dk, 0], srow[0], m16)
                                s0 = T.simd.vcvt(srow[0], "float32", part=0)
                                s1 = T.simd.vcvt(srow[0], "float32", part=1)
                                T.simd.vmula(acc_e[0], s0, qvec, m32)
                                T.simd.vmula(acc_o[0], s1, qvec, m32)
                        se = T.simd.vmuls(acc_e[0], T.float32(scale), m32)
                        so = T.simd.vmuls(acc_o[0], T.float32(scale), m32)
                        ob0 = T.simd.vcvt(se, dtype, part=0, sat=False)
                        ob1 = T.simd.vcvt(so, dtype, part=1, sat=False)
                        omer = T.simd.vor(T.reinterpret(ob0, "uint16x128"),
                                          T.reinterpret(ob1, "uint16x128"), m16)
                        T.simd.vsts(o_raw[cur, 0], T.reinterpret(omer, vdtype), m16)

                    T.ascend_set_flag("V_MTE3", 4)
                    T.ascend_wait_flag("V_MTE3", 4)
                    T.copy(o_raw[cur, :], O[request, head, :])
                    T.copy(state_ub[cur, :, :], NewState[request, head, :, :],
                           l2_cache_ctrl=store_l2)
                    T.ascend_set_flag("MTE3_S", 5 + cur)

                    u2 = (step + 2) * blocks + bx
                    if u2 < works:
                        nxt = (step + 2) % nslot
                        if step >= 1:
                            T.ascend_wait_flag("MTE3_S", 5 + nxt)
                        head2 = u2 % heads
                        req2 = u2 // heads
                        T.copy(Q[req2, head2, :], q_raw[nxt, :])
                        T.copy(K[req2, head2, :], k_raw[nxt, :])
                        T.copy(Gk[req2, head2, :], g_raw[nxt, :])
                        T.copy(V[req2, head2, :], v_raw[nxt, :])
                        T.copy(State[req2, head2, :, :], state_ub[nxt, :, :],
                               l2_cache_ctrl=_STATE_L2)
                        T.ascend_set_flag("MTE2_V", nxt)

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


def build(batch, heads, dim_k, dim_v, scale, dtype, unroll=None, store_l2=0):
    """Build the bf16-row SIMD kernel.

    ``store_l2`` is the GM cache policy for the ``NewState`` UB->GM store only:
    0 = NORMAL_FIRST_VICTIM (write-allocate), None restores the TileLang default
    4 = NOTALLOC_CLEAN.
    """
    if unroll is None:
        unroll = _UNROLL
    return _decode_simd(batch, heads, dim_k, dim_v, scale, dtype, unroll, store_l2)

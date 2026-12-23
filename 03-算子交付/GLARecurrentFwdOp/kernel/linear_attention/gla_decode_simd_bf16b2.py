"""Copy-on-write full-bf16 readout (B2) row path with a TWO-chain readout accumulator.

Same body as ``gla_decode_simd_bf16b2`` (bf16 state update + bf16 readout, 8 vector
instructions per state row) except the readout accumulator is split by DK row parity
into ``acc[0]`` (even dk) / ``acc[1]`` (odd dk) and merged with one bf16 ``vadd``
before the scale.  Motivation: with a single bf16 vmula chain the 128-term readout is
latency-bound (the B2 A/B/A shows 11->8 instr/row saving only ~75 cycles/head instead
of the ~384 expected from issue rate), so the chain depth is halved to 64 and each
chain is only touched every other row; the arithmetic per row and the 5 UB accesses
per row are unchanged, plus one vadd per head.

Precision: CPU simulation (4 seeds x 8 cases, manifest distribution) gives o max|err|
2.4e-4..6.1e-4 (smaller than the one-chain B2's 4.9e-4..1.1e-3 because two shorter
bf16 chains add less rounding variance), n > tol(0.003) = 0 everywhere; NewState
unchanged (bf16 1 ulp, same as the bf16-state body).

The rest of this docstring is the B2 body description:

Copy-on-write full-bf16 (B2) row path for the GLA decode SIMD body.

New file only (gate ``TILEOPS_GLA_BF16B``); the delivered ``gla_decode.py``,
``gla_decode_simd.py`` and every existing variant (L2 / split / async / bf16 /
acc2) are not modified.

Why
---
``gla_decode_simd_bf16`` keeps the state update in the input dtype but still
reads out in fp32: per 128-element state row it issues 1 vld + 2 BRC_B16 + 1
BRC_B32 + 1 vmul + 1 vmadd + 1 vsts + 2 vcvt widen + 2 vmula(f32) = 11 vector
instructions.  The two vcvt widens and the two half-width fp32 vmula exist only
because the readout accumulator is fp32.  The DP/AIV vector unit also has a
128-lane bf16/fp16 multiply-accumulate, so accumulating the 128 readout terms in
the input dtype collapses that to one vmula: 1 vld + 3 BRC_B16 + 1 vmul + 1
vmadd + 1 vsts + 1 vmula = **8 instructions per row** (27% fewer than 11, half
of the delivered fp32 body's 16).  ``q`` no longer needs to be widened to fp32
(or deinterleaved into the even/odd q32 layout) in the prep VF, and the fp32
q32 staging buffer disappears from UB.

Precision
---------
Both the state update and the readout now round to the input dtype.  Relative
to the fp32 reference the NewState error is unchanged (one input-dtype ulp,
same as ``gla_decode_simd_bf16``), while ``o`` now carries the bf16 readout
accumulation (128 sequential input-dtype roundings instead of a 64-lane fp32
accumulate per half).  CPU simulation of the manifest input distribution
(q/k/v/state ~ N(0, 0.1), gk ~ -U(0, 1), 3 seeds x 8 cases) gives o max |err|
4.9e-4 .. 1.1e-3 (vs 1.22e-4 for the bf16-state/fp32-readout body) and
**n > tol(0.003) = 0** everywhere; the manifest tolerance is absolute 0.003
while |o| is ~0.03.  This is a deliberate accuracy trade and is **not
bit-exact**; the final scale multiply is still done in fp32 (two vcvt widens +
two vmuls once per head) so the only new rounding is the accumulation itself.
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
    """Peak UB of the full-bf16 SIMD body: one ring slot when flat, three when persistent."""
    slots = 1 if works <= 56 else 3
    width = 4 if dtype == "float32" else 2
    dv_pad = _align_up(dim_v, 32)
    per_slot = (dim_k * dv_pad * width   # state
                + dim_k * width          # decay (dtype, natural order)
                + 3 * dim_k * width      # q/k/g raw
                + 2 * dv_pad * width)    # v/o raw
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
    zero = T.bfloat16(0.0) if dtype == "bfloat16" else T.float16(0.0)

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

                    # ---- decay -> dtype (natural order), once per head ----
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
                    T.ascend_set_flag("V_S", 3)
                    T.ascend_wait_flag("V_S", 3)

                    # ---- rows: bf16 update (2 ALU) + bf16 readout (1), 8 instr ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16)
                        vf = T.simd.vld(v_raw[cur, 0])
                        acc = T.simd.alloc_local(2, dtype)
                        acc[0] = T.simd.vdup(zero, dtype)
                        acc[1] = T.simd.vdup(zero, dtype)
                        srow = T.simd.alloc_local(1, dtype)
                        nrow = T.simd.alloc_local(1, dtype)
                        for base in range(0, dim_k, unroll):
                            for j in T.Unroll(0, unroll, 1, explicit=True):
                                dk = base + j
                                srow[0] = T.simd.vld(state_ub[cur, dk, 0])
                                dvec = T.simd.vld(decay16[cur, dk],
                                                  dist="BRC_B16")
                                kvec = T.simd.vld(k_raw[cur, dk],
                                                  dist="BRC_B16")
                                qvec = T.simd.vld(q_raw[cur, dk],
                                                  dist="BRC_B16")
                                nrow[0] = T.simd.vmul(vf, kvec, m16)
                                T.simd.vmadd(srow[0], dvec, nrow[0], m16)
                                T.simd.vsts(state_ub[cur, dk, 0], srow[0], m16)
                                T.simd.vmula(acc[j], srow[0], qvec, m16)
                        acsum = T.simd.vadd(acc[0], acc[1], m16)
                        a0 = T.simd.vcvt(acsum, "float32", part=0)
                        a1 = T.simd.vcvt(acsum, "float32", part=1)
                        se = T.simd.vmuls(a0, T.float32(scale), m32)
                        so = T.simd.vmuls(a1, T.float32(scale), m32)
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
    """Build the full-bf16-row SIMD kernel.

    ``store_l2`` is the GM cache policy for the ``NewState`` UB->GM store only:
    0 = NORMAL_FIRST_VICTIM (write-allocate), None restores the TileLang default
    4 = NOTALLOC_CLEAN.
    """
    if unroll is None:
        unroll = _UNROLL
    return _decode_simd(batch, heads, dim_k, dim_v, scale, dtype, unroll, store_l2)

"""Ascend 950 wide-row TopKSelectFwdOp v7: v6 with two selection micro-opts.

v7 = v6 + only the selection stages, all checks/fallback/streaming/decode
identical to v6:

  * stage 3 (hi16 radix count) accumulates the per-vector count into 4
    independent int16 accumulators (quads of 4 pool vectors, tail loop for
    NPG % 4) and reduces them once with vcadd; integer addition is exact, the
    count is unchanged.
  * stage 5 (lo16 tie search) loads the tie vector once instead of per bit,
    peels the bit-15 step as a signed candidate 0 (prefix 0 or -32768), keeps
    the prefix in the signed key domain so the per-bit sign xor and the
    per-bit -32768 vdup disappear, and drops the redundant TIE_NPG accumulator
    add (TIE_NPG == 1).  The emit/widen code and sv semantics are unchanged.
  Both micro-opts are emitted only for NPG >= 16 (the wide k2048 pool); the
  k1024 shape keeps the v6 code byte-for-byte (whole-op A/B/A showed the k2048
  gain and a small k1024 regression, so the gate is shape-specialized).

Same-window probe (card 5, kernel-only events, n=65536, rows=32768, probes
P0=v6, P7=4-acc stage3, P8=stage5 trim):
  k1024 P7 6.2351 -> 6.2272 ms, P8 6.2152 ms;
  k2048 P7 6.6385 -> 6.6254 ms, P8 6.5667 ms.
"""


from __future__ import annotations

import functools
import os
from typing import ClassVar

import torch

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.ascend.attention.topk_select_v2 import (
    AscendTopKSelectV2Kernel,
    CH,
    KMAX,
    NMAX,
    SAMP,
    _blocks_for,
    pool_for,
    slab_for,
)

__all__ = ["AscendTopKSelectV7Kernel", "supports"]

TIE_CAP = 128  # low-key tie buffer capacity (uint16 items); overflow -> host fallback
TIE_NPG = TIE_CAP // CH
OB_EXTRA = 128  # padding lanes for the emit scatter; clamp keeps this safe


def supports(call: TopKSelectCall) -> bool:
    if call.kv_group != 1 or call.dtype != torch.float32 or call.out_dtype != torch.int32:
        return False
    n, k, rows = call.seq_len_kv, call.topk, call.batch * call.seq_len
    if k <= 0 or k > KMAX or k % CH != 0:
        return False
    # The selection stage compares 16-bit halves of fp32 values; it also needs the
    # emit/widen loop to see whole 128-lane vectors of output.
    if not slab_for(n) or n % CH or n > NMAX or n % SAMP or pool_for_v3b(k) >= n:
        return False
    return rows >= 1


def _i16(v: int) -> int:
    v &= 0xFFFF
    return v if v < 0x8000 else v - 0x10000


def _blocks_v3(rows: int) -> int:
    """Persistent grid: one block per AIV (56 on 950PR), strided over rows.

    v2 used 256 blocks x 128 rows = 5 waves of 56 AIV (last wave 32/56, 91.4%
    occupancy).  With selection the kernel is vector-bound, so the 8.6% wave tail
    is real; a 56-block persistent grid removes it (rows need not divide blocks;
    the row body is guarded).
    """
    b = int(os.environ.get("TOPKV3_BLOCKS", "56"))
    return max(1, min(b, rows))



def pool_for_v3b(k: int) -> int:
    """Candidate pool width for v3b: centred C window of ~10 sigma.

    v3's pool_for is k*1.25: k1024 -> 1280 = k + 7.5 sigma, which is not enough
    to keep both C<k and C>pc rare (measured 4..9 C<k rows / 32768).  k2048's
    2560 = k + 10.6 sigma is fine, so this only widens small k.
    """
    forced = int(os.environ.get("TOPKV3B_PC", "0") or 0)
    if forced:
        return forced
    want = k + int(10.0 * 1.07 * (k ** 0.5))
    want = (want + CH - 1) // CH * CH
    return max(pool_for(k), want)


@functools.lru_cache(maxsize=8)
def _topk_v7(rows: int, n: int, k: int, blocks: int):
    slab = slab_for(n)
    pc = pool_for_v3b(k)
    NSLAB = n // slab
    NCH = slab // CH
    NSTEP = (rows + blocks - 1) // blocks
    guard = pc + slab
    NPG = pc // CH
    OB = k + OB_EXTRA

    @T.prim_func
    def main(
        XB: T.Tensor((rows, 2 * n), "bfloat16"),
        Tp: T.Tensor((blocks,), "float32"),
        Tp2: T.Tensor((blocks,), "float32"),
        Out: T.Tensor((rows, k), "int32"),
        Info: T.Tensor((rows,), "int32"),
    ):
        _dims = (rows, n, blocks, pc, k)
        with T.Kernel(blocks) as bx:
            xb = T.alloc_shared((2 * slab,), "bfloat16")
            cidx = T.alloc_shared((guard,), "uint16")
            clo = T.alloc_shared((guard,), "uint16")
            chi = T.alloc_shared((guard,), "uint16")
            tie = T.alloc_shared((TIE_CAP,), "uint16")
            obuf = T.alloc_shared((OB,), "uint16")
            outb = T.alloc_shared((k,), "int32")
            infb = T.alloc_shared((64,), "int32")
            stf = T.alloc_shared((4,), "float32")
            stf2 = T.alloc_shared((8,), "float32")
            stc = T.alloc_shared((CH,), "int16")
            strc = T.alloc_shared((CH,), "int16")
            scnt = T.alloc_shared((4,), "int32")
            sc16 = T.alloc_shared((8,), "int16")
            T.copy(Tp[bx : bx + 1], stf[0:1])
            T.copy(Tp2[bx : bx + 1], stf2[0:1])

            pref = T.alloc_var("int32", init=0)
            pref2 = T.alloc_var("int32", init=0)
            okv = T.alloc_var("int32", init=0)
            infoval = T.alloc_var("int32", init=0)
            gtc = T.alloc_var("int32", init=0)
            tie_n = T.alloc_var("int32", init=0)
            ngt_lo = T.alloc_var("int32", init=0)
            needeq = T.alloc_var("int32", init=0)

            for step in T.serial(NSTEP):
                row = step * blocks + bx
                if row < rows:
                    # ---- pool empty-slot prefill: chi=0xFF80, clo=0 => -inf
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        h80 = T.simd.vdup(T.uint16(0xFF80), "uint16", m16)
                        z16u = T.simd.vdup(T.uint16(0), "uint16", m16)
                        z16i = T.simd.vdup(T.int16(0), "int16", m16)
                        T.simd.vsts(stc[0], z16i, m16)
                        T.simd.vsts(strc[0], T.simd.vci(0, "int16"), m16)
                        for u in T.serial(NPG):
                            T.simd.vsts(chi[u * CH], h80, m16)
                            T.simd.vsts(clo[u * CH], z16u, m16)
                            T.simd.vsts(cidx[u * CH], z16u, m16)

                    # ---- 1) streaming DMA + compaction (same as v2)
                    for s in T.Pipelined(NSLAB, num_stages=max(1, 3)):
                        T.copy(XB[row, 2 * s * slab : 2 * (s + 1) * slab], xb[: 2 * slab])
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            one16 = T.simd.vdup(T.int16(1), "int16", m16)
                            zero16 = T.simd.vdup(T.int16(0), "int16", m16)
                            idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                            pcv = T.simd.vdup(T.int16(pc), "int16", m16)
                            tp = T.simd.vld(stf[0], dist="BRC_B32")
                            tpb = T.simd.vdupv(
                                T.simd.vcvt(tp, "bfloat16", round="ROUND_Z"), m16, "POS_LOWEST"
                            )
                            ramp = T.simd.alloc_local((1,), "int16")
                            ramp[0] = T.simd.vld(strc[0])
                            acc = T.simd.alloc_local((1,), "int16")
                            acc[0] = T.simd.vmin(
                                T.simd.vld(stc[0], dist="BRC_B16"), pcv, m16
                            )
                            for c in T.serial(NCH):
                                pair = T.simd.vld2(xb[c * 2 * CH], dist="DINTLV_B16")
                                keep = T.simd.vcmp(pair[1], tpb, m16, op="ge")
                                rank = T.simd.vusqz(keep, "int16")
                                addr = T.simd.vadd(acc[0], rank, m16)
                                T.simd.vscatter(
                                    T.reinterpret(
                                        T.simd.vadds(ramp[0], T.int16(c * CH), m16),
                                        "uint16x128",
                                    ),
                                    cidx[0],
                                    T.reinterpret(addr, "uint16x128"),
                                    keep,
                                )
                                T.simd.vscatter(
                                    T.reinterpret(pair[0], "uint16x128"),
                                    clo[0],
                                    T.reinterpret(addr, "uint16x128"),
                                    keep,
                                )
                                T.simd.vscatter(
                                    T.reinterpret(pair[1], "uint16x128"),
                                    chi[0],
                                    T.reinterpret(addr, "uint16x128"),
                                    keep,
                                )
                                acc[0] = T.simd.vselr(
                                    T.simd.vadd(
                                        addr,
                                        T.simd.vsel(one16, zero16, keep),
                                        m16,
                                    ),
                                    idx127,
                                )
                            ramp[0] = T.simd.vadds(ramp[0], T.int16(slab), m16)
                            T.simd.vsts(strc[0], ramp[0], m16)
                            T.simd.vsts(stc[0], acc[0], m16)
                            T.simd.mem_bar("VST_VLD")

                    # ---- 2) selection: transform pool halves to ordered int16 keys (in place)
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        x7fff = T.simd.vdup(T.int16(0x7FFF), "int16", m16)
                        xffff = T.simd.vdup(T.int16(-1), "int16", m16)
                        x8000 = T.simd.vdup(T.int16(-32768), "int16", m16)
                        for u in T.serial(NPG):
                            hi = T.reinterpret(T.simd.vld(chi[u * CH]), "int16x128")
                            lo = T.reinterpret(T.simd.vld(clo[u * CH]), "int16x128")
                            neg = T.simd.vcmps(hi, T.int16(0), m16, op="lt")
                            khi = T.simd.vsel(T.simd.vxor(hi, x7fff, m16), hi, neg)
                            klo0 = T.simd.vsel(T.simd.vxor(lo, xffff, m16), lo, neg)
                            klo = T.simd.vxor(klo0, x8000, m16)
                            T.simd.vsts(
                                chi[u * CH], T.reinterpret(khi, "uint16x128"), m16
                            )
                            T.simd.vsts(
                                clo[u * CH], T.reinterpret(klo, "uint16x128"), m16
                            )
                        T.simd.mem_bar("VST_VLD")

                    # ---- 2b) value bracket for the k-th key: [bf16(tp), bf16(tp2)].
                    # v3b used max(pool) as the upper end; for k2048 that is 0x4090 vs
                    # tp 0x3FE7 (15 count passes) while the true k-th key sits ~6 sigma
                    # inside [tp, tp2] (5 passes).  Tp2 is a host estimate of the k-th
                    # value (quantile at k - QK2*sigma), so this is pure pruning: a row
                    # whose k-th key leaves the bracket fails the count checks in
                    # stages 4/5 and is re-sorted on the host.
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        x7fff = T.simd.vdup(T.int16(0x7FFF), "int16", m16)
                        one16 = T.simd.pset(16, "PAT_VL1")
                        fv0 = T.simd.vld(stf[0], dist="BRC_B32")
                        hv0 = T.reinterpret(
                            T.simd.vcvt(fv0, "bfloat16", round="ROUND_Z"), "int16x128"
                        )
                        ng0 = T.simd.vcmps(hv0, T.int16(0), m16, op="lt")
                        k0 = T.simd.vsel(T.simd.vxor(hv0, x7fff, m16), hv0, ng0)
                        T.simd.vsts(
                            sc16[0],
                            k0,
                            one16,
                            dist="ONEPT_B16",
                            extent=1,
                        )
                        fv1 = T.simd.vld(stf2[0], dist="BRC_B32")
                        hv1 = T.reinterpret(
                            T.simd.vcvt(fv1, "bfloat16", round="ROUND_Z"), "int16x128"
                        )
                        ng1 = T.simd.vcmps(hv1, T.int16(0), m16, op="lt")
                        k1 = T.simd.vsel(T.simd.vxor(hv1, x7fff, m16), hv1, ng1)
                        T.simd.vsts(
                            sc16[1],
                            k1,
                            one16,
                            dist="ONEPT_B16",
                            extent=1,
                        )

                    # ---- 3) bit-radix search on hi16 (signed key space), constant bits skipped
                    lvo = T.cast(sc16[0], "int32") + 32768
                    hvo = T.cast(sc16[1], "int32") + 32768
                    hdiff = lvo ^ hvo
                    pref = 0
                    for b in T.serial(16):
                        bitv = T.int32(1) << (15 - b)
                        if hdiff >= bitv:
                            cand = pref | bitv
                            cbits = cand ^ 0x8000
                            cval = T.if_then_else(cbits >= 32768, cbits - 65536, cbits)
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                tv = T.simd.vdup(T.cast(cval, "int16"), "int16", m16)
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                if NPG >= 16:
                                    acc0 = T.simd.alloc_local((1,), "int16")
                                    acc1 = T.simd.alloc_local((1,), "int16")
                                    acc2 = T.simd.alloc_local((1,), "int16")
                                    acc3 = T.simd.alloc_local((1,), "int16")
                                    acc0[0] = zero_i
                                    acc1[0] = zero_i
                                    acc2[0] = zero_i
                                    acc3[0] = zero_i
                                    for u in T.serial(NPG // 4):
                                        hi0 = T.reinterpret(
                                            T.simd.vld(chi[(4 * u) * CH]), "int16x128"
                                        )
                                        hi1 = T.reinterpret(
                                            T.simd.vld(chi[(4 * u + 1) * CH]), "int16x128"
                                        )
                                        hi2 = T.reinterpret(
                                            T.simd.vld(chi[(4 * u + 2) * CH]), "int16x128"
                                        )
                                        hi3 = T.reinterpret(
                                            T.simd.vld(chi[(4 * u + 3) * CH]), "int16x128"
                                        )
                                        keep0 = T.simd.vcmp(hi0, tv, m16, op="ge")
                                        keep1 = T.simd.vcmp(hi1, tv, m16, op="ge")
                                        keep2 = T.simd.vcmp(hi2, tv, m16, op="ge")
                                        keep3 = T.simd.vcmp(hi3, tv, m16, op="ge")
                                        acc0[0] = T.simd.vadd(
                                            acc0[0], T.simd.vsel(one_i, zero_i, keep0), m16
                                        )
                                        acc1[0] = T.simd.vadd(
                                            acc1[0], T.simd.vsel(one_i, zero_i, keep1), m16
                                        )
                                        acc2[0] = T.simd.vadd(
                                            acc2[0], T.simd.vsel(one_i, zero_i, keep2), m16
                                        )
                                        acc3[0] = T.simd.vadd(
                                            acc3[0], T.simd.vsel(one_i, zero_i, keep3), m16
                                        )
                                    for u in T.serial(NPG % 4):
                                        hit = T.reinterpret(
                                            T.simd.vld(chi[(4 * (NPG // 4) + u) * CH]),
                                            "int16x128",
                                        )
                                        keept = T.simd.vcmp(hit, tv, m16, op="ge")
                                        acc0[0] = T.simd.vadd(
                                            acc0[0], T.simd.vsel(one_i, zero_i, keept), m16
                                        )
                                    s01 = T.simd.vadd(acc0[0], acc1[0], m16)
                                    s23 = T.simd.vadd(acc2[0], acc3[0], m16)
                                    tot = T.simd.vcadd(T.simd.vadd(s01, s23, m16), m16)
                                else:
                                    acc = T.simd.alloc_local((1,), "int16")
                                    acc[0] = zero_i
                                    for u in T.serial(NPG):
                                        hi = T.reinterpret(T.simd.vld(chi[u * CH]), "int16x128")
                                        keep = T.simd.vcmp(hi, tv, m16, op="ge")
                                        acc[0] = T.simd.vadd(
                                            acc[0], T.simd.vsel(one_i, zero_i, keep), m16
                                        )
                                    tot = T.simd.vcadd(acc[0], m16)
                                one32 = T.simd.pset(32, "PAT_VL1")
                                T.simd.vsts(
                                    scnt[0], tot, one32, dist="ONEPT_B32", extent=1
                                )
                            if scnt[0] >= k:
                                pref = pref | bitv
                        else:
                            if (lvo & bitv) != 0:
                                pref = pref | bitv

                    # ---- 4) one pass over the pool: count gt (hi > thr) and ties
                    # (hi == thr); scatter the gt indices into obuf[0:gtc) and the
                    # tie indices into the aligned tail obuf[k:k+tie_n) with ONE
                    # vscatter (per-lane address chosen by vsel), and scatter the
                    # tie lo16 keys into tie[].  This replaces v5's stage-4
                    # extraction plus the whole stage-6 full-pool re-scan.
                    tbits = pref ^ 0x8000
                    tval = T.if_then_else(tbits >= 32768, tbits - 65536, tbits)
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        tv = T.simd.vdup(T.cast(tval, "int16"), "int16", m16)
                        one_i = T.simd.vdup(T.int16(1), "int16", m16)
                        zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                        idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                        capm1 = T.simd.vdup(T.int16(OB - 1), "int16", m16)
                        tiecapm1 = T.simd.vdup(T.int16(TIE_CAP - 1), "int16", m16)
                        kbase = T.simd.vdup(T.int16(k), "int16", m16)
                        sent = T.simd.vdup(T.int16(-32768), "int16", m16)
                        for u in T.serial(TIE_NPG):
                            T.simd.vsts(
                                tie[u * CH], T.reinterpret(sent, "uint16x128"), m16
                            )
                        gacc = T.simd.alloc_local((1,), "int16")
                        gacc[0] = zero_i
                        tacc = T.simd.alloc_local((1,), "int16")
                        tacc[0] = zero_i
                        for u in T.serial(NPG):
                            hi = T.reinterpret(T.simd.vld(chi[u * CH]), "int16x128")
                            lo = T.reinterpret(T.simd.vld(clo[u * CH]), "int16x128")
                            ci = T.simd.vld(cidx[u * CH])
                            gt = T.simd.vcmp(hi, tv, m16, op="gt")
                            eq = T.simd.vcmp(hi, tv, m16, op="eq")
                            rk_g = T.simd.vusqz(gt, "int16")
                            addr_g = T.simd.vadd(gacc[0], rk_g, m16)
                            rk_t = T.simd.vusqz(eq, "int16")
                            addr_t0 = T.simd.vadd(tacc[0], rk_t, m16)
                            addr_t = T.simd.vadd(addr_t0, kbase, m16)
                            addr_gc = T.simd.vmin(addr_g, capm1, m16)
                            addr_tc = T.simd.vmin(addr_t, capm1, m16)
                            addr = T.simd.vsel(addr_gc, addr_tc, gt)
                            keep = T.simd.por(gt, eq, m16)
                            T.simd.vscatter(
                                ci,
                                obuf[0],
                                T.reinterpret(addr, "uint16x128"),
                                keep,
                            )
                            taddr_c = T.simd.vmin(addr_t0, tiecapm1, m16)
                            T.simd.vscatter(
                                T.reinterpret(lo, "uint16x128"),
                                tie[0],
                                T.reinterpret(taddr_c, "uint16x128"),
                                eq,
                            )
                            gacc[0] = T.simd.vselr(
                                T.simd.vadd(
                                    addr_g, T.simd.vsel(one_i, zero_i, gt), m16
                                ),
                                idx127,
                            )
                            tacc[0] = T.simd.vselr(
                                T.simd.vadd(
                                    addr_t0, T.simd.vsel(one_i, zero_i, eq), m16
                                ),
                                idx127,
                            )
                        one16 = T.simd.pset(16, "PAT_VL1")
                        T.simd.vsts(
                            sc16[0], gacc[0], one16, dist="ONEPT_B16", extent=1
                        )
                        T.simd.vsts(
                            sc16[1], tacc[0], one16, dist="ONEPT_B16", extent=1
                        )
                        T.simd.mem_bar("VST_VLD")

                    # ---- 5) validity, then ONE VF: branchless lo16 search on the
                    # tie group (v4/v5 form, all in vector registers), emit the tie
                    # winners (lo > lo_thr, then first needeq lo == lo_thr) from the
                    # obuf tail into obuf[gtc:k), and widen obuf -> outb.
                    gtc = T.cast(sc16[0], "int32")
                    tie_n = T.cast(sc16[1], "int32")
                    rc = k - gtc
                    okv = 0
                    if (
                        rc >= 1
                        and rc <= tie_n
                        and stc[0] >= k
                        and stc[0] <= pc
                    ):
                        okv = 1
                    needeq = 0
                    count_gt = 0
                    count_eq = 0
                    count_eq2 = 0
                    if okv == 1:
                        if tie_n <= TIE_CAP:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                                rcv = T.simd.vdup(T.cast(rc, "int16"), "int16", m16)
                                gtcv = T.simd.vdup(T.cast(gtc, "int16"), "int16", m16)
                                capm1 = T.simd.vdup(T.int16(OB - 1), "int16", m16)
                                if NPG >= 16:
                                    xneg = T.simd.vdup(T.int16(-32768), "int16", m16)
                                    lo_t = T.reinterpret(T.simd.vld(tie[0]), "int16x128")
                                    prefv = T.simd.alloc_local((1,), "int16")
                                    # bit 15 peeled: signed candidate 0 (u-domain 0x8000)
                                    keep0 = T.simd.vcmp(lo_t, zero_i, m16, op="ge")
                                    rk0 = T.simd.vusqz(keep0, "int16")
                                    cl0 = T.simd.vselr(rk0, idx127)
                                    k10 = T.simd.vselr(
                                        T.simd.vsel(one_i, zero_i, keep0), idx127
                                    )
                                    cnt0 = T.simd.vadd(cl0, k10, m16)
                                    ge0 = T.simd.vcmp(cnt0, rcv, m16, op="ge")
                                    prefv[0] = T.simd.vsel(zero_i, xneg, ge0)
                                    for b in range(15):
                                        bitc = 1 << (14 - b)
                                        cand = T.simd.vor(
                                            prefv[0],
                                            T.simd.vdup(
                                                T.cast(T.int32(bitc), "int16"), "int16", m16
                                            ),
                                            m16,
                                        )
                                        keep = T.simd.vcmp(lo_t, cand, m16, op="ge")
                                        rk = T.simd.vusqz(keep, "int16")
                                        cl = T.simd.vselr(rk, idx127)
                                        k1 = T.simd.vselr(
                                            T.simd.vsel(one_i, zero_i, keep), idx127
                                        )
                                        cntv = T.simd.vadd(cl, k1, m16)
                                        ge = T.simd.vcmp(cntv, rcv, m16, op="ge")
                                        prefv[0] = T.simd.vsel(cand, prefv[0], ge)
                                    sv = prefv[0]
                                else:
                                    prefv = T.simd.alloc_local((1,), "int16")
                                    # unsigned search space u in [0, 65535]; compare value
                                    # is the signed key u ^ 0x8000 (see the per-bit xor).
                                    prefv[0] = zero_i
                                    cntv = T.simd.alloc_local((1,), "int16")
                                    for b in range(16):
                                        bitc = 1 << (15 - b)
                                        bits = bitc - 65536 if bitc >= 32768 else bitc
                                        candu = T.simd.vor(
                                            prefv[0],
                                            T.simd.vdup(T.int16(bits), "int16", m16),
                                            m16,
                                        )
                                        cand = T.simd.vxor(
                                            candu,
                                            T.simd.vdup(T.int16(-32768), "int16", m16),
                                            m16,
                                        )
                                        cntv[0] = zero_i
                                        for u in T.serial(TIE_NPG):
                                            lo = T.reinterpret(
                                                T.simd.vld(tie[u * CH]), "int16x128"
                                            )
                                            keep = T.simd.vcmp(lo, cand, m16, op="ge")
                                            rk = T.simd.vusqz(keep, "int16")
                                            cl = T.simd.vselr(rk, idx127)
                                            k1 = T.simd.vselr(
                                                T.simd.vsel(one_i, zero_i, keep), idx127
                                            )
                                            cntv[0] = T.simd.vadd(
                                                cntv[0],
                                                T.simd.vadd(cl, k1, m16),
                                                m16,
                                            )
                                        ge = T.simd.vcmp(cntv[0], rcv, m16, op="ge")
                                        prefv[0] = T.simd.vsel(candu, prefv[0], ge)
                                    sv = T.simd.vxor(
                                        prefv[0],
                                        T.simd.vdup(T.int16(-32768), "int16", m16),
                                        m16,
                                    )
                                # ---- emit the tie winners
                                lo = T.reinterpret(
                                    T.simd.vld(tie[0]), "int16x128"
                                )
                                idxv = T.simd.vld(obuf[k])
                                lane = T.simd.vci(0, "int16")
                                mtie = T.simd.vcmps(
                                    lane, T.cast(tie_n, "int16"), m16, op="lt"
                                )
                                m_gt = T.simd.pand(
                                    T.simd.vcmp(lo, sv, m16, op="gt"), mtie, m16
                                )
                                m_eq = T.simd.pand(
                                    T.simd.vcmp(lo, sv, m16, op="eq"), mtie, m16
                                )
                                rk_g = T.simd.vusqz(m_gt, "int16")
                                addr_g = T.simd.vadd(gtcv, rk_g, m16)
                                cnt_g = T.simd.vselr(
                                    T.simd.vadd(
                                        rk_g,
                                        T.simd.vsel(one_i, zero_i, m_gt),
                                        m16,
                                    ),
                                    idx127,
                                )
                                needv = T.simd.vsub(rcv, cnt_g, m16)
                                rk_e = T.simd.vusqz(m_eq, "int16")
                                base_e = T.simd.vadd(gtcv, cnt_g, m16)
                                addr_e = T.simd.vadd(base_e, rk_e, m16)
                                take = T.simd.vcmp(rk_e, needv, m16, op="lt")
                                m_eq2 = T.simd.pand(m_eq, take, m16)
                                addr_gc = T.simd.vmin(addr_g, capm1, m16)
                                addr_ec = T.simd.vmin(addr_e, capm1, m16)
                                T.simd.vscatter(
                                    idxv,
                                    obuf[0],
                                    T.reinterpret(addr_gc, "uint16x128"),
                                    m_gt,
                                )
                                T.simd.vscatter(
                                    idxv,
                                    obuf[0],
                                    T.reinterpret(addr_ec, "uint16x128"),
                                    m_eq2,
                                )
                                cnt_eq = T.simd.vselr(
                                    T.simd.vadd(
                                        rk_e,
                                        T.simd.vsel(one_i, zero_i, m_eq),
                                        m16,
                                    ),
                                    idx127,
                                )
                                rk_e2 = T.simd.vusqz(m_eq2, "int16")
                                cnt_eq2 = T.simd.vselr(
                                    T.simd.vadd(
                                        rk_e2,
                                        T.simd.vsel(one_i, zero_i, m_eq2),
                                        m16,
                                    ),
                                    idx127,
                                )
                                T.simd.mem_bar("VST_VLD")
                                z16 = T.simd.vdup(T.uint16(0), "uint16", m16)
                                full = T.simd.pset(32)
                                for u in T.serial(k // CH):
                                    io = T.simd.vintlv(
                                        T.simd.vld(obuf[u * CH]), z16
                                    )
                                    T.simd.vsts(
                                        outb[u * CH],
                                        T.reinterpret(io[0], "int32x64"),
                                        full,
                                    )
                                    T.simd.vsts(
                                        outb[u * CH + 64],
                                        T.reinterpret(io[1], "int32x64"),
                                        full,
                                    )
                                one16 = T.simd.pset(16, "PAT_VL1")
                                T.simd.vsts(
                                    sc16[2], cnt_g, one16, dist="ONEPT_B16", extent=1
                                )
                                T.simd.vsts(
                                    sc16[3], cnt_eq, one16, dist="ONEPT_B16", extent=1
                                )
                                T.simd.vsts(
                                    sc16[4], cnt_eq2, one16, dist="ONEPT_B16", extent=1
                                )
                            count_gt = T.cast(sc16[2], "int32")
                            count_eq = T.cast(sc16[3], "int32")
                            count_eq2 = T.cast(sc16[4], "int32")
                            needeq = rc - count_gt
                            if (
                                needeq < 1
                                or needeq > count_eq
                                or count_eq2 != needeq
                                or count_gt >= rc
                                or count_gt + count_eq < rc
                                or gtc + count_gt + count_eq2 != k
                            ):
                                okv = 0
                        else:
                            okv = 0
                    infoval = stc[0]
                    if okv == 0:
                        infoval = k - 1
                    with T.SimdVF():
                        one32 = T.simd.pset(32, "PAT_VL1")
                        T.simd.vsts(
                            infb[0],
                            T.simd.vdup(T.cast(infoval, "int32"), "int32", one32),
                            one32,
                            dist="ONEPT_B32",
                            extent=1,
                        )
                    if okv == 1:
                        T.copy(outb[:k], Out[row, :k])
                    T.copy(infb[:1], Info[row : row + 1])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


class AscendTopKSelectV7Kernel(AscendTopKSelectV2Kernel):
    """Wide-row single-pass coarse top-k with in-UB selection (v6, env-gated)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v3", "ascend-v3b", "ascend-v4", "ascend-v5", "ascend-v6"}
    )

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.batch * call.seq_len < 4:
            # decode (rows=1) stays on v3b: v4's second quantile costs 3 extra
            # host launches and buys nothing on the 18 us short-kernel path.
            return "v6 serves wide multi-row shapes only (rows >= 4)"
        if not supports(call):
            return "unsupported shape for the wide-row in-UB top-k v6"
        return None

    def __init__(self, call: TopKSelectCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        Kernel.__init__(
            self, device_index=call.device.index if call.device is not None else None
        )
        self.call = call
        self.rows = call.batch * call.seq_len
        self.n = call.seq_len_kv
        self.k = call.topk
        self.pc = pool_for_v3b(self.k)
        self.blocks = _blocks_v3(self.rows)
        qk = os.environ.get("TOPKV4_QK", "")
        self.QK = float(qk) if qk else 5.33
        qk2 = os.environ.get("TOPKV4_QK2", "")
        self.QK2 = float(qk2) if qk2 else 5.33
        self.kernel = _topk_v7(self.rows, self.n, self.k, self.blocks)
        self.last_nbad = -1

    def _init_tp(self, flat: torch.Tensor):
        """Lower threshold Tp (compaction) plus upper bracket Tp2 (k-th value).

        Tp is the v3b quantile at k + QK*sigma; Tp2 is the quantile at
        k - QK2*sigma, used only to bracket the k-th key in the in-UB search
        (a row outside the bracket is re-sorted on the host, so both are
        pruning heuristics).  Both come from the same single sort.
        """
        blocks, n, k = self.blocks, self.n, self.k
        nr = min(self.NSAMP, flat.shape[0])
        seg = min(self.SEG, n)
        sig = 1.07 * (k ** 0.5)
        j1 = max(1, min(seg, int(round((k + self.QK * sig) * seg / n))))
        j2 = max(1, min(seg, int(round((k - self.QK2 * sig) * seg / n))))
        sv = flat[:nr, :seg].sort(dim=-1, descending=True).values
        tp = sv[:, j1 - 1].mean().expand(blocks).contiguous()
        tp2 = sv[:, j2 - 1].mean().expand(blocks).contiguous()
        return tp, tp2

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        call = self.call
        rows, n, k, pc = self.rows, self.n, self.k, self.pc
        flat = index_score.contiguous().view(rows, n)
        tp, tp2 = self._init_tp(flat)
        out, info = self.kernel(flat.view(torch.bfloat16), tp, tp2)
        ic = info.to("cpu")
        nbad = int(((ic < k) | (ic > pc)).sum())
        self.last_nbad = nbad
        if os.environ.get("TOPKV7_DEBUG", "0") == "1":
            print(f"[v7] nbad={nbad}", flush=True)
        if nbad:
            badmask = (info < k) | (info > pc)
            bad = badmask.to("cpu").nonzero().flatten().to(flat.device)
            ref = flat[bad].sort(dim=-1, descending=True).indices[:, :k]
            out[bad] = ref.to(out.dtype)
        return out.view(call.batch, call.seq_len, 1, k).to(call.out_dtype).contiguous()


# env gate: opt-in dispatch key (default off)
if os.environ.get("TILEOPS_TOPK_V7", "0") == "1":
    from tileops.backend import register_kernel_type as _rkt7

    _rkt7("TopKSelectFwdOp", "ascend-v7", AscendTopKSelectV7Kernel)

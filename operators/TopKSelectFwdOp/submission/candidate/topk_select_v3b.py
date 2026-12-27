"""Ascend 950 wide-row TopKSelectFwdOp v3b: v3 with no host full-row sort for
the two data-dependent row cases (boundary duplicates, tie overflow) and a
candidate pool wide enough that C stays inside [k, pc].

v3b keeps v3's streaming compaction and in-UB radix selection and changes only
the tail of the selection:

  * TIE_CAP overflow: the lo16 tie search runs straight over the pool with
    (hi == thr & lo >= cand) instead of the 256-slot tie buffer;
  * boundary duplicates: the emit pass scatters the strictly-greater entries,
    then exactly `needeq` entries of the (hi == thr & lo == lo_thr) group in
    pool order (= ascending original index, matching torch.sort's tie-break).
    v3 emitted every equal element and therefore produced k+1 indices, which
    made the host fall back on 5..14 rows per 32768 for randn data;
  * k1024 pool 1280 -> 1408 and QK=5.33 for every k, so C is centred in the
    pool with ~5 sigma on both sides (v3's 1280 pool gave C<k on 4..9 rows).

Rows still fall back to the same host full-row sort only if C is outside
[k, pc] (a sampling-threshold tail) or any count check fails.

Env gate: TILEOPS_TOPK_V3B=1 registers "ascend-v3b" preferred over
ascend, ascend-v2 and ascend-v3.  TOPKV3B_QK / TOPKV3B_PC override the tuning.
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

__all__ = ["AscendTopKSelectV3BKernel", "supports"]

TIE_CAP = 256  # low-key tie buffer capacity (uint16 items); overflow -> host fallback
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
def _topk_v3b(rows: int, n: int, k: int, blocks: int):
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
            stc = T.alloc_shared((CH,), "int16")
            strc = T.alloc_shared((CH,), "int16")
            scnt = T.alloc_shared((4,), "int32")
            sc16 = T.alloc_shared((4,), "int16")
            T.copy(Tp[bx : bx + 1], stf[0:1])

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

                    # ---- 2b) k-th hi bracket: every pool candidate is >= bf16(tp), and the
                    # k-th hi is <= max(pool).  Bits shared by the bracket endpoints need no
                    # count pass (k1024: tp 2.09 vs max 4.6 -> high 8 bits fixed, 8/16 passes).
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        mx = T.simd.alloc_local((1,), "int16")
                        mx[0] = T.reinterpret(T.simd.vld(chi[0]), "int16x128")
                        for u in T.serial(1, NPG):
                            hi = T.reinterpret(T.simd.vld(chi[u * CH]), "int16x128")
                            mx[0] = T.simd.vmax(mx[0], hi, m16)
                        rmax = T.simd.vcmax(mx[0], m16)
                        tpv = T.simd.vld(stf[0], dist="BRC_B32")
                        tpbv = T.simd.vcvt(tpv, "bfloat16", round="ROUND_Z")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        T.simd.vsts(
                            sc16[0],
                            T.reinterpret(tpbv, "int16x128"),
                            one16,
                            dist="ONEPT_B16",
                            extent=1,
                        )
                        T.simd.vsts(sc16[1], rmax, one16, dist="ONEPT_B16", extent=1)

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

                    # ---- 4) extract tie group (hi == thr) low keys, count gt / ties
                    tbits = pref ^ 0x8000
                    tval = T.if_then_else(tbits >= 32768, tbits - 65536, tbits)
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        tv = T.simd.vdup(T.cast(tval, "int16"), "int16", m16)
                        one_i = T.simd.vdup(T.int16(1), "int16", m16)
                        zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                        idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                        capm1 = T.simd.vdup(T.int16(TIE_CAP - 1), "int16", m16)
                        sent = T.simd.vdup(T.int16(-32768), "int16", m16)
                        for u in T.serial(TIE_NPG):
                            T.simd.vsts(
                                tie[u * CH], T.reinterpret(sent, "uint16x128"), m16
                            )
                        acc = T.simd.alloc_local((1,), "int16")
                        acc[0] = zero_i
                        tacc = T.simd.alloc_local((1,), "int16")
                        tacc[0] = zero_i
                        for u in T.serial(NPG):
                            hi = T.reinterpret(T.simd.vld(chi[u * CH]), "int16x128")
                            lo = T.reinterpret(T.simd.vld(clo[u * CH]), "int16x128")
                            gt = T.simd.vcmp(hi, tv, m16, op="gt")
                            eq = T.simd.vcmp(hi, tv, m16, op="eq")
                            acc[0] = T.simd.vadd(
                                acc[0], T.simd.vsel(one_i, zero_i, gt), m16
                            )
                            rank = T.simd.vusqz(eq, "int16")
                            addr = T.simd.vadd(tacc[0], rank, m16)
                            addr_c = T.simd.vmin(addr, capm1, m16)
                            T.simd.vscatter(
                                T.reinterpret(lo, "uint16x128"),
                                tie[0],
                                T.reinterpret(addr_c, "uint16x128"),
                                eq,
                            )
                            tacc[0] = T.simd.vselr(
                                T.simd.vadd(addr, T.simd.vsel(one_i, zero_i, eq), m16),
                                idx127,
                            )
                        tot = T.simd.vcadd(acc[0], m16)
                        one32 = T.simd.pset(32, "PAT_VL1")
                        T.simd.vsts(scnt[0], tot, one32, dist="ONEPT_B32", extent=1)
                        one16 = T.simd.pset(16, "PAT_VL1")
                        T.simd.vsts(
                            sc16[0], tacc[0], one16, dist="ONEPT_B16", extent=1
                        )
                        T.simd.mem_bar("VST_VLD")

                    # ---- 5) scalar validity + lo16 binary search on the tie group
                    gtc = scnt[0]
                    tie_n = T.cast(sc16[0], "int32")
                    rc = k - gtc
                    okv = 0
                    if (
                        rc >= 1
                        and rc <= tie_n
                        and stc[0] >= k
                        and stc[0] <= pc
                    ):
                        okv = 1
                    pref2 = 0
                    if okv == 1:
                        for b in T.serial(16):
                            cand2 = pref2 | (T.int32(1) << (15 - b))
                            c2bits = cand2 ^ 0x8000
                            c2val = T.if_then_else(
                                c2bits >= 32768, c2bits - 65536, c2bits
                            )
                            if tie_n <= TIE_CAP:
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    tv = T.simd.vdup(
                                        T.cast(c2val, "int16"), "int16", m16
                                    )
                                    one_i = T.simd.vdup(
                                        T.int16(1), "int16", m16
                                    )
                                    zero_i = T.simd.vdup(
                                        T.int16(0), "int16", m16
                                    )
                                    acc = T.simd.alloc_local((1,), "int16")
                                    acc[0] = zero_i
                                    for u in T.serial(TIE_NPG):
                                        lo = T.reinterpret(
                                            T.simd.vld(tie[u * CH]), "int16x128"
                                        )
                                        keep = T.simd.vcmp(lo, tv, m16, op="ge")
                                        acc[0] = T.simd.vadd(
                                            acc[0],
                                            T.simd.vsel(one_i, zero_i, keep),
                                            m16,
                                        )
                                    tot = T.simd.vcadd(acc[0], m16)
                                    one32 = T.simd.pset(32, "PAT_VL1")
                                    T.simd.vsts(
                                        scnt[0],
                                        tot,
                                        one32,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                            else:
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    thv = T.simd.vdup(
                                        T.cast(tval, "int16"), "int16", m16
                                    )
                                    tv = T.simd.vdup(
                                        T.cast(c2val, "int16"), "int16", m16
                                    )
                                    one_i = T.simd.vdup(
                                        T.int16(1), "int16", m16
                                    )
                                    zero_i = T.simd.vdup(
                                        T.int16(0), "int16", m16
                                    )
                                    acc = T.simd.alloc_local((1,), "int16")
                                    acc[0] = zero_i
                                    for u in T.serial(NPG):
                                        hi = T.reinterpret(
                                            T.simd.vld(chi[u * CH]), "int16x128"
                                        )
                                        lo = T.reinterpret(
                                            T.simd.vld(clo[u * CH]), "int16x128"
                                        )
                                        eq = T.simd.vcmp(hi, thv, m16, op="eq")
                                        ge = T.simd.vcmp(lo, tv, m16, op="ge")
                                        keep = T.simd.pand(eq, ge, m16)
                                        acc[0] = T.simd.vadd(
                                            acc[0],
                                            T.simd.vsel(one_i, zero_i, keep),
                                            m16,
                                        )
                                    tot = T.simd.vcadd(acc[0], m16)
                                    one32 = T.simd.pset(32, "PAT_VL1")
                                    T.simd.vsts(
                                        scnt[0],
                                        tot,
                                        one32,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                            if scnt[0] >= rc:
                                pref2 = pref2 | (T.int32(1) << (15 - b))

                    # ---- 5b) how many tie elements are strictly above lo_thr; the
                    # remaining rank comes from the equal-lo group, and only that
                    # many of them may be emitted (v3 emitted all equal-lo entries,
                    # so a duplicate k-th / (k+1)-th fp32 value produced k+1 indices
                    # and the host had to sort the row).
                    ngt_lo = 0
                    needeq = 0
                    if okv == 1:
                        l2bits = pref2 ^ 0x8000
                        l2val = T.if_then_else(
                            l2bits >= 32768, l2bits - 65536, l2bits
                        )
                        if tie_n <= TIE_CAP:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                tv = T.simd.vdup(
                                    T.cast(l2val, "int16"), "int16", m16
                                )
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                acc = T.simd.alloc_local((1,), "int16")
                                acc[0] = zero_i
                                for u in T.serial(TIE_NPG):
                                    lo = T.reinterpret(
                                        T.simd.vld(tie[u * CH]), "int16x128"
                                    )
                                    keep = T.simd.vcmp(lo, tv, m16, op="gt")
                                    acc[0] = T.simd.vadd(
                                        acc[0],
                                        T.simd.vsel(one_i, zero_i, keep),
                                        m16,
                                    )
                                tot = T.simd.vcadd(acc[0], m16)
                                one32 = T.simd.pset(32, "PAT_VL1")
                                T.simd.vsts(
                                    scnt[0],
                                    tot,
                                    one32,
                                    dist="ONEPT_B32",
                                    extent=1,
                                )
                        else:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                thv = T.simd.vdup(
                                    T.cast(tval, "int16"), "int16", m16
                                )
                                tv = T.simd.vdup(
                                    T.cast(l2val, "int16"), "int16", m16
                                )
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                acc = T.simd.alloc_local((1,), "int16")
                                acc[0] = zero_i
                                for u in T.serial(NPG):
                                    hi = T.reinterpret(
                                        T.simd.vld(chi[u * CH]), "int16x128"
                                    )
                                    lo = T.reinterpret(
                                        T.simd.vld(clo[u * CH]), "int16x128"
                                    )
                                    eq = T.simd.vcmp(hi, thv, m16, op="eq")
                                    gt = T.simd.vcmp(lo, tv, m16, op="gt")
                                    keep = T.simd.pand(eq, gt, m16)
                                    acc[0] = T.simd.vadd(
                                        acc[0],
                                        T.simd.vsel(one_i, zero_i, keep),
                                        m16,
                                    )
                                tot = T.simd.vcadd(acc[0], m16)
                                one32 = T.simd.pset(32, "PAT_VL1")
                                T.simd.vsts(
                                    scnt[0],
                                    tot,
                                    one32,
                                    dist="ONEPT_B32",
                                    extent=1,
                                )
                        ngt_lo = scnt[0]
                        needeq = rc - ngt_lo
                        if needeq < 1:
                            okv = 0

                    # ---- 6) emit: (hi > thr) | (hi == thr & lo > lo_thr) fills
                    # slots [0, k - needeq); then the first needeq elements of the
                    # (hi == thr & lo == lo_thr) group (pool order = ascending
                    # original index) fill the rest.
                    if okv == 1:
                        l2bits = pref2 ^ 0x8000
                        l2val = T.if_then_else(
                            l2bits >= 32768, l2bits - 65536, l2bits
                        )
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            thv = T.simd.vdup(T.cast(tval, "int16"), "int16", m16)
                            tlv = T.simd.vdup(T.cast(l2val, "int16"), "int16", m16)
                            one_i = T.simd.vdup(T.int16(1), "int16", m16)
                            zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                            idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                            capm1 = T.simd.vdup(T.int16(OB - 1), "int16", m16)
                            needv = T.simd.vdup(
                                T.cast(needeq, "int16"), "int16", m16
                            )
                            basev = T.simd.vdup(
                                T.cast(k - needeq, "int16"), "int16", m16
                            )
                            oacc = T.simd.alloc_local((1,), "int16")
                            oacc[0] = zero_i
                            eacc = T.simd.alloc_local((1,), "int16")
                            eacc[0] = zero_i
                            for u in T.serial(NPG):
                                hi = T.reinterpret(
                                    T.simd.vld(chi[u * CH]), "int16x128"
                                )
                                lo = T.reinterpret(
                                    T.simd.vld(clo[u * CH]), "int16x128"
                                )
                                ci = T.simd.vld(cidx[u * CH])
                                m_gt = T.simd.vcmp(hi, thv, m16, op="gt")
                                m_eq = T.simd.vcmp(hi, thv, m16, op="eq")
                                m_lgt = T.simd.vcmp(lo, tlv, m16, op="gt")
                                keep = T.simd.por(
                                    m_gt, T.simd.pand(m_eq, m_lgt, m16), m16
                                )
                                rank = T.simd.vusqz(keep, "int16")
                                addr = T.simd.vadd(oacc[0], rank, m16)
                                addr_c = T.simd.vmin(addr, capm1, m16)
                                T.simd.vscatter(
                                    ci,
                                    obuf[0],
                                    T.reinterpret(addr_c, "uint16x128"),
                                    keep,
                                )
                                oacc[0] = T.simd.vselr(
                                    T.simd.vadd(
                                        addr, T.simd.vsel(one_i, zero_i, keep), m16
                                    ),
                                    idx127,
                                )
                                m_leq = T.simd.vcmp(lo, tlv, m16, op="eq")
                                keep_e = T.simd.pand(m_eq, m_leq, m16)
                                rank_e = T.simd.vusqz(keep_e, "int16")
                                addr_e = T.simd.vadd(eacc[0], rank_e, m16)
                                take_e = T.simd.vcmp(addr_e, needv, m16, op="lt")
                                keep_e2 = T.simd.pand(keep_e, take_e, m16)
                                addr_full = T.simd.vadd(addr_e, basev, m16)
                                addr_fc = T.simd.vmin(addr_full, capm1, m16)
                                T.simd.vscatter(
                                    ci,
                                    obuf[0],
                                    T.reinterpret(addr_fc, "uint16x128"),
                                    keep_e2,
                                )
                                eacc[0] = T.simd.vmin(
                                    T.simd.vselr(
                                        T.simd.vadd(
                                            addr_e,
                                            T.simd.vsel(one_i, zero_i, keep_e),
                                            m16,
                                        ),
                                        idx127,
                                    ),
                                    needv,
                                    m16,
                                )
                            T.simd.mem_bar("VST_VLD")
                            z16 = T.simd.vdup(T.uint16(0), "uint16", m16)
                            full = T.simd.pset(32)
                            for u in T.serial(k // CH):
                                io = T.simd.vintlv(T.simd.vld(obuf[u * CH]), z16)
                                T.simd.vsts(
                                    outb[u * CH], T.reinterpret(io[0], "int32x64"), full
                                )
                                T.simd.vsts(
                                    outb[u * CH + 64],
                                    T.reinterpret(io[1], "int32x64"),
                                    full,
                                )
                            one16 = T.simd.pset(16, "PAT_VL1")
                            T.simd.vsts(
                                sc16[0], oacc[0], one16, dist="ONEPT_B16", extent=1
                            )
                            T.simd.vsts(
                                sc16[1], eacc[0], one16, dist="ONEPT_B16", extent=1
                            )
                        if (
                            T.cast(sc16[0], "int32") + T.cast(sc16[1], "int32") != k
                            or T.cast(sc16[1], "int32") != needeq
                        ):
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

    return tilelang.compile(main, target="ascend", out_idx=[2, 3])


class AscendTopKSelectV3BKernel(AscendTopKSelectV2Kernel):
    """Wide-row single-pass coarse top-k with in-UB selection (v3b, env-gated)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v3"}
    )

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not supports(call):
            return "unsupported shape for the wide-row in-UB top-k v3b"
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
        qk = os.environ.get("TOPKV3B_QK", "")
        self.QK = float(qk) if qk else 5.33
        self.kernel = _topk_v3b(self.rows, self.n, self.k, self.blocks)
        self.last_nbad = -1

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        # Same host tail as v3: read Info, and only for rows whose C is outside
        # [k, pc] fall back to the same full-row sort as v2/v3.
        call = self.call
        rows, n, k, pc = self.rows, self.n, self.k, self.pc
        flat = index_score.contiguous().view(rows, n)
        tp = self._init_tp(flat)
        out, info = self.kernel(flat.view(torch.bfloat16), tp)
        ic = info.to("cpu")
        nbad = int(((ic < k) | (ic > pc)).sum())
        self.last_nbad = nbad
        if nbad:
            badmask = (info < k) | (info > pc)
            bad = badmask.to("cpu").nonzero().flatten().to(flat.device)
            ref = flat[bad].sort(dim=-1, descending=True).indices[:, :k]
            out[bad] = ref.to(out.dtype)
        return out.view(call.batch, call.seq_len, 1, k).to(call.out_dtype).contiguous()


# env gate: opt-in dispatch key
if os.environ.get("TILEOPS_TOPK_V3B", "0") == "1":
    from tileops.backend import register_kernel_type as _rkt2

    _rkt2("TopKSelectFwdOp", "ascend-v3b", AscendTopKSelectV3BKernel)

"""Ascend 950 wide-row TopKSelectFwdOp v5: v4 with a 1-vector lo16 tie search.

v5 = v4 with a single change: TIE_CAP 256 -> 128.  The lo16 tie search then
scans one bf16 vector (TIE_NPG=1) instead of two.  The tie group is the number
of pool elements whose hi16 equals the k-th key's bf16 bin; measured on randn
k1024/k2048 it is ~40-70, so 128 keeps >8 sigma of headroom.  A row whose tie
group is wider than 128 still takes the unchanged v4 path: okv=0 and a per-row
host full-row sort.  Every count check of v4 is unchanged, so no row can emit a
wrong answer.

R3 experiments that were measured and rejected (kept in the working notes only):
  * batching the per-row 4-byte Info DMA via a contiguous row chunk per block
    (per-row Info is only ~30 us of exposed time once selection is present, and
    the chunked rows lost HBM locality: k2048 6.87 -> 6.97 ms);
  * moving the previous row's selection into the s==0 iteration of the current
    row's T.Pipelined slab loop for cross-row overlap (the pipeline lost its
    prefetch and the kernel ran 6.40 -> 8.47 ms on k1024).

The v4 description follows.

Ascend 950 wide-row TopKSelectFwdOp v4: v3b with a host-bracketed hi key
search, a branchless single-VF lo key search, and host fallback for the
tie-overflow rows.

v4 changes only the selection tail of v3b (streaming compaction is identical):

  * hi16 bracket: v3b bracketed the k-th key as [bf16(Tp), max(pool)]; the max
    is ~2x the k-th value, so the bit-radix pass count was 8 (k1024) / 15
    (k2048).  v4 asks the host for a second quantile (k - QK2*sigma) and
    brackets [bf16(Tp), bf16(Tp2)], which is 4 / 5 count passes.
  * lo16 search: v3b ran 16 SimdVF launches + 16 scalar count read-backs per
    row over the tie buffer; v4 keeps the whole 16-bit search (plus the
    "strictly above" count) in vector registers, one VF launch per row.
  * a tie group wider than TIE_CAP (degenerate duplicate rows) is no longer
    searched over the whole pool: the row is marked bad (okv=0) and re-sorted
    on the host, exactly like the C-out-of-range rows.

Both brackets are pruning heuristics, not correctness knobs: every row ends
with count checks (C in [k, pc], total emitted == k, needeq consistency) and
any mismatch sets okv=0, which makes the host re-sort that row with the same
full-row sort v2/v3 already use.  Rows < 4 (decode) stay on v3b.

Env gate: TILEOPS_TOPK_V5=1 registers "ascend-v5" preferred over ascend,
ascend-v2, ascend-v3, ascend-v3b and ascend-v4.  TILEOPS_TOPK_V5 defaults to 0.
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

__all__ = ["AscendTopKSelectV5Kernel", "supports"]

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
def _topk_v5(rows: int, n: int, k: int, blocks: int):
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
            sc16 = T.alloc_shared((4,), "int16")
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
                    # ---- 5) lo16 selection on the tie group, one branchless VF.
                    # v3b ran a 16-iteration bit loop with a SimdVF and a scalar
                    # count read-back per bit (16 VF launches + 16 syncs per row)
                    # over a TIE_NPG-vector buffer.  v4 keeps the whole 16-bit
                    # search in vector registers: pref stays an int16 vector, the
                    # per-vector count is summed with vusqz/vselr (no vcadd, no
                    # scalar round trip), and the count is compared against rc in
                    # vector lanes.  The same VF also computes ngt_lo = #{lo >
                    # lo_thr} = #{lo >= lo_thr + 1}, replacing v3b's 5b pass.
                    # A tie group wider than TIE_CAP is re-sorted on the host.
                    pref2 = 0
                    ngt_lo = 0
                    needeq = 0
                    if okv == 1:
                        if tie_n <= TIE_CAP:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                                rcv = T.simd.vdup(T.cast(rc, "int16"), "int16", m16)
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
                                    # unsigned search space -> signed key compare value
                                    cand = T.simd.vxor(
                                        candu, T.simd.vdup(T.int16(-32768), "int16", m16), m16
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
                                            cntv[0], T.simd.vadd(cl, k1, m16), m16
                                        )
                                    ge = T.simd.vcmp(cntv[0], rcv, m16, op="ge")
                                    prefv[0] = T.simd.vsel(candu, prefv[0], ge)
                                sv = T.simd.vxor(
                                    prefv[0], T.simd.vdup(T.int16(-32768), "int16", m16), m16
                                )
                                cand1 = T.simd.vadds(sv, T.int16(1), m16)
                                cntv[0] = zero_i
                                for u in T.serial(TIE_NPG):
                                    lo = T.reinterpret(
                                        T.simd.vld(tie[u * CH]), "int16x128"
                                    )
                                    keep = T.simd.vcmp(lo, cand1, m16, op="ge")
                                    rk = T.simd.vusqz(keep, "int16")
                                    cl = T.simd.vselr(rk, idx127)
                                    k1 = T.simd.vselr(
                                        T.simd.vsel(one_i, zero_i, keep), idx127
                                    )
                                    cntv[0] = T.simd.vadd(
                                        cntv[0], T.simd.vadd(cl, k1, m16), m16
                                    )
                                one16 = T.simd.pset(16, "PAT_VL1")
                                T.simd.vsts(
                                    sc16[2],
                                    sv,
                                    one16,
                                    dist="ONEPT_B16",
                                    extent=1,
                                )
                                T.simd.vsts(
                                    sc16[3],
                                    cntv[0],
                                    one16,
                                    dist="ONEPT_B16",
                                    extent=1,
                                )
                            # sc16[2] holds the signed key; +32768 puts it back in
                            # the unsigned bit form the emit stage expects.
                            pref2 = T.cast(sc16[2], "int32") + 32768
                            ngt_lo = T.cast(sc16[3], "int32")
                            needeq = rc - ngt_lo
                            if needeq < 1:
                                okv = 0
                        else:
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

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


class AscendTopKSelectV5Kernel(AscendTopKSelectV2Kernel):
    """Wide-row single-pass coarse top-k with in-UB selection (v4, env-gated)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend", "ascend-v2", "ascend-v3", "ascend-v3b", "ascend-v4"}
    )

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.batch * call.seq_len < 4:
            # decode (rows=1) stays on v3b: v4's second quantile costs 3 extra
            # host launches and buys nothing on the 18 us short-kernel path.
            return "v5 serves wide multi-row shapes only (rows >= 4)"
        if not supports(call):
            return "unsupported shape for the wide-row in-UB top-k v5"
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
        self.kernel = _topk_v5(self.rows, self.n, self.k, self.blocks)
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
        if os.environ.get("TOPKV5_DEBUG", "0") == "1":
            print(f"[v5] nbad={nbad}", flush=True)
        if nbad:
            badmask = (info < k) | (info > pc)
            bad = badmask.to("cpu").nonzero().flatten().to(flat.device)
            ref = flat[bad].sort(dim=-1, descending=True).indices[:, :k]
            out[bad] = ref.to(out.dtype)
        return out.view(call.batch, call.seq_len, 1, k).to(call.out_dtype).contiguous()


# env gate: opt-in dispatch key (default off)
if os.environ.get("TILEOPS_TOPK_V5", "0") == "1":
    from tileops.backend import register_kernel_type as _rkt5

    _rkt5("TopKSelectFwdOp", "ascend-v5", AscendTopKSelectV5Kernel)

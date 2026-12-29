"""Ascend 950 wide-row TopKSelectFwdOp v3: pool stays in UB, selection in-kernel.

v2 (``topk_select_v2.py``) streams index_score once, compacts candidates into a
(rows, pc) pool in HBM (PV fp32 + PI int32), then the host runs ``torch.topk`` on
that pool and ``torch.gather``.  The pool round-trip + host selection is 2.27 ms of
the 8.87 ms prefill-k2048 op (device union; see work/perf/ops/full/01-TopKSelectFwdOp.md).

v3 keeps v2's streaming compaction byte-for-byte and replaces the pool dump with an
exact selection on the pool that is already resident in UB:

  1. transform each candidate's fp32 bit pattern (hi16/low16) into a pair of
     order-preserving signed int16 keys (hi is float-ordered, low is compared only
     inside an equal-hi group and is stored XOR 0x8000 so signed compare matches
     unsigned mantissa order);
  2. 16-step binary search on hi with vector counting (vcadd of per-lane 0/1);
  3. compact the hi==thr tie group's low keys into a small UB buffer with vusqz +
     vscatter (uint16 items, the one vscatter form the compiler accepts), then
     16-step binary search on the tie group's low keys for the remaining rank;
  4. one emit pass over the pool (hi > thr) | (hi == thr & lo >= lo_thr) scatters
     the original uint16 indices into obuf, which is widened to int32 and DMA'd out.

Rows whose candidate count is out of range, whose tie group overflows the tie
buffer, or whose selected count is not exactly k get ``Info[row] = k - 1``; the host
falls back to the same full-row ``sort`` as v2.  The op therefore never returns a
wrong row for degenerate inputs (duplicates, NaN/inf codes, tiny windows).

Env gate: this module only registers the ``ascend-v3`` dispatch key when
``TILEOPS_TOPK_V3=1``.  It does not touch the v2 default.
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

__all__ = ["AscendTopKSelectV3Kernel", "supports"]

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
    if not slab_for(n) or n % CH or n > NMAX or n % SAMP or pool_for(k) >= n:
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


@functools.lru_cache(maxsize=8)
def _topk_v3(rows: int, n: int, k: int, blocks: int):
    slab = slab_for(n)
    pc = pool_for(k)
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
                    rc = k - scnt[0]
                    okv = 0
                    if (
                        sc16[0] <= TIE_CAP
                        and rc >= 1
                        and rc <= sc16[0]
                        and stc[0] >= k
                        and stc[0] <= pc
                    ):
                        okv = 1
                    pref2 = 0
                    if okv == 1:
                        for b in T.serial(16):
                            cand2 = pref2 | (T.int32(1) << (15 - b))
                            c2bits = cand2 ^ 0x8000
                            c2val = T.if_then_else(c2bits >= 32768, c2bits - 65536, c2bits)
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                tv = T.simd.vdup(T.cast(c2val, "int16"), "int16", m16)
                                one_i = T.simd.vdup(T.int16(1), "int16", m16)
                                zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                                acc = T.simd.alloc_local((1,), "int16")
                                acc[0] = zero_i
                                for u in T.serial(TIE_NPG):
                                    lo = T.reinterpret(
                                        T.simd.vld(tie[u * CH]), "int16x128"
                                    )
                                    keep = T.simd.vcmp(lo, tv, m16, op="ge")
                                    acc[0] = T.simd.vadd(
                                        acc[0], T.simd.vsel(one_i, zero_i, keep), m16
                                    )
                                tot = T.simd.vcadd(acc[0], m16)
                                one32 = T.simd.pset(32, "PAT_VL1")
                                T.simd.vsts(
                                    scnt[0], tot, one32, dist="ONEPT_B32", extent=1
                                )
                            if scnt[0] >= rc:
                                pref2 = pref2 | (T.int32(1) << (15 - b))

                    # ---- 6) emit: pool indices with (hi > thr) | (hi == thr & lo >= lo_thr)
                    if okv == 1:
                        l2bits = pref2 ^ 0x8000
                        l2val = T.if_then_else(l2bits >= 32768, l2bits - 65536, l2bits)
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            thv = T.simd.vdup(T.cast(tval, "int16"), "int16", m16)
                            tlv = T.simd.vdup(T.cast(l2val, "int16"), "int16", m16)
                            one_i = T.simd.vdup(T.int16(1), "int16", m16)
                            zero_i = T.simd.vdup(T.int16(0), "int16", m16)
                            idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                            capm1 = T.simd.vdup(T.int16(OB - 1), "int16", m16)
                            oacc = T.simd.alloc_local((1,), "int16")
                            oacc[0] = zero_i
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
                                m_lo = T.simd.vcmp(lo, tlv, m16, op="ge")
                                keep = T.simd.por(
                                    m_gt, T.simd.pand(m_eq, m_lo, m16), m16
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
                        if sc16[0] != k:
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


class AscendTopKSelectV3Kernel(AscendTopKSelectV2Kernel):
    """Wide-row single-pass coarse top-k with in-UB selection (env-gated v3)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend", "ascend-v2"})

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not supports(call):
            return "unsupported shape for the wide-row in-UB top-k v3"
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
        self.pc = pool_for(self.k)
        self.blocks = _blocks_v3(self.rows)
        # k1024's pool (pc=1280) only leaves ~2 sigma above the k-th quantile, so the
        # shipped QK=5.33 target made ~10% of rows overflow pc and fall back to a
        # full-row sort (8.3 vs 20.3 ms bimodal).  Pull the target down to k+3 sigma
        # for k<=1024: C stays inside pc and the row falls back only on the rare
        # C<k (~1e-4).
        self.QK = 3.0 if self.k <= 1024 else 5.33
        self.kernel = _topk_v3(self.rows, self.n, self.k, self.blocks)
        self.last_nbad = -1

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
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
if os.environ.get("TILEOPS_TOPK_V3", "0") == "1":
    from tileops.backend import register_kernel_type as _rkt

    _rkt("TopKSelectFwdOp", "ascend-v3", AscendTopKSelectV3Kernel)

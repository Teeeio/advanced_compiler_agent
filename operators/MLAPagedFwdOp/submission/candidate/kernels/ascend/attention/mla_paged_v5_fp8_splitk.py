"""Ascend 950 paged MLA forward, split-KV + combine (TILEOPS_MLA_IMPL=v5fp8sk).

New file; the default ``mla_paged_v5_fp8.py`` / ``mla_paged_fused.py`` behaviour is
untouched (only one env-gated dispatch branch is added for ``v5fp8sk``).  It serves only
the ragged decode case (batch 8, s_q 1, heads 128, page 64, 16-bit cache, causal) and
falls back to the unmodified v5fp8 kernel for every other shape.

A single long KV loop (`ds-v3-ragged`: 20 tiles on the longest request) uses only 16 of
the 28 cube cores.  Phase 1 splits each (request, head-block) KV range into <=7-tile
segments following the static plan measured in
``work/perf/probe_ragged_plan.py`` (20 -> 7+7+6, 16 -> 7+5+4, 14 -> 7+7, 8 -> 4+4,
6/3/1 single; 32 segments, 28 cores, two steps, makespan 7 tiles) and writes one fp32
partial ``(O, row_sum)`` per segment.  The max-free softmax makes partials mergeable by
plain addition: no rescaling, no max.  Phase 2 is a small vector kernel that merges the
1-3 partials of each output block, divides by the summed row sums, casts to the output
dtype and writes ``lse = log(sum)``.

Not bit-exact against v5fp8 (the PV / row_sum fp32 accumulation order changes); it is
validated against the float32 reference within the dtype tolerance.

Below is the inherited v5fp8 kernel body it copies (the FP8 branches are unused here).

--- v5fp8 ---
Copy of ``mla_paged_v5``; the default files stay untouched.  An FP8 cache is read
and converted inside the kernel (AIV: GM->UB ``UNPK4_B8``, vcvt fp8->f32->bf16/fp16,
UB->L1) instead of one ``kv_cache.to(q.dtype)`` pass over the whole pool.  Every E4M3
value is exact in either 16-bit dtype, so the result is bit-identical to the
16-bit-cache path.

Ascend 950 fused paged MLA forward (absorbed form) -- DMA-lead-time build.

Same math as ``mla_paged_fused``; the page gather is split out of the QK so it can be
issued one ``consume_tile`` earlier (``MLAV5_ORDER=late``).  ``MLAV5_ORDER=early``
reproduces the delivered kernel exactly.

One TileLang mixed kernel replaces the per-request torch loop of
``mla_paged.py``:

* the score ``q @ k^T`` runs on Cube with an **fp32 L0C accumulator** and is
  copied to UB as float32, so the score is never rounded before the softmax
  (the contract needs ``max|lse diff| <= 2e-4`` and a float16 score round costs
  4e-3);
* the softmax runs on the SIMD units in float32 and packs the probabilities into
  the query dtype, the only rounding the reference itself does;
* ``p @ v`` runs on Cube, accumulated in fp32 in L0C across the whole KV loop.

Softmax is **max-free**: ``p = exp(scale * score)`` and ``lse = log(sum p)``.
Removing the running-max subtraction removes both the per-tile rescale of the
output accumulator (which would dominate the vector cost at dv=512) and the
second pass over the scores; ``p`` is a plain fp32 exponential, so the sum stays
accurate to the fp32 accumulation error.  This holds while ``|scale * q.k|``
stays inside the fp32 exp range (< ~88); the manifest shapes sit near 1.  The
op layer keeps the torch path for every call this specialization does not serve.

Task layout: one task is ``_BQ`` heads of one query token (``_BQ`` score rows);
the KV loop walks ``_BK``-key tiles, each one **two** pages of the paged cache
gathered straight through ``block_table`` (no de-paging pass, no host loop).
Two pages per tile halve the per-tile serialisation cost: the page gather, the
``p`` staging and the cube/vector hand-offs are paid once per 128 keys instead
of once per 64.  The QK reduction is staged into L0A/L0B two chunks at a time
and the KV loop is two-stage pipelined, so the page gather overlaps the cube
work.

The two pages live in two independent L1 buffers because a GM->L1 ND->NZ copy
may only target a zero-based destination region, and they feed two separate
(``BQ, BP``) fp32 score accumulators: every L0 gemm region must have a zero
origin, so a single ``(BQ, BK)`` accumulator cannot be filled in column halves.
The softmax writes its row-major probability tile with one 256B store per row --
``vdintlv`` splits the two 64-column fp32 halves into even/odd lanes so the two
narrow conversions re-interleave into column order 0..127 and ``vor`` merges
them -- leaving the ND->NZ reorder to the UB->L1 copy.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from tileops.kernels.ascend.attention.mla_paged_v5_fp8 import (
    AscendMLAPagedV5Fp8Kernel,
)
from tileops.kernels.ascend.attention.nsa_common import calibrated_cube_blocks

__all__ = ["AscendMLAPagedV5Fp8SplitKKernel", "supports", "build_plan"]

_BQ = 64        # score rows per task: one query token x 64 heads
_BP = 64        # cached keys in one page
_BK = 2 * _BP   # cached keys per KV tile (two pages)
_KC = 192       # QK reduction chunk staged into L0A/L0B (three per tile)
_DV = 256       # value columns per PV gemm
_VL = 64        # fp32 SIMD lanes
_ROWS = _BQ // 2  # score rows one AIV owns after the M-split
_DTYPE = {16: "float16", 32: "bfloat16"}
_ORDER = os.environ.get("MLAV5_ORDER", "late")
_DSPLIT = int(os.environ.get("MLAV5_DSPLIT", "1"))
_SLOTS = int(os.environ.get("MLAV5_SLOTS", "2"))
_A5 = frozenset(os.environ.get("MLAV5_ABL", "").split(","))
_SVER = int(os.environ.get("MLAV5_SVER", "2"))
_PVER = int(os.environ.get("MLAV5_PVER", "1"))
_STAGES = int(os.environ.get("MLAV5_STAGES", "2"))
# Split-KV plan (see work/perf/probe_ragged_plan.py): max tiles per segment, max segments
# per output block (the longest ragged request is 20 tiles -> 7+7+6 = 3), and the
# static split of the four ragged tile counts that is not the generic balanced split.
_MAX_SEG_TILES = 7
_MAX_SEGMENTS_PER_OUT = 4
_STATIC_SPLIT = {20: (7, 7, 6), 16: (7, 5, 4), 14: (7, 7), 8: (4, 4)}
# Combine kernel: 22 rows per block, 3 blocks per 64-row output block with a row stride
# of 21 (blocks cover rows 0-21, 21-42, 42-63; rows 21 and 42 are recomputed and written
# twice by adjacent blocks with identical bits -- same segments, same math). 48 blocks
# for the 16 outputs fit in one wave of the 56 AIVs; the 16-row/64-block version needed
# two waves and measured 6.1 us vs 5.5 us on work/perf/probe_combine_variant.py.
_COMBINE_ROWS = 22
_COMBINE_BLOCKS_PER_OUT = 3
_COMBINE_ROW_STRIDE = 21
# Opt-in (default 0): store the split-K partial O as fp16 instead of fp32
# (part_sum stays fp32).  Halves the phase-1 write and combine read traffic.
_FP16P_ENV = "TILEOPS_MLA_SPLITK_FP16P"


def supports(dtype, dim, dim_v, page_size, heads, s_q, quantized) -> bool:
    """Whether this specialization serves the call (else the torch path runs)."""
    return (
        (dtype == "float16" or dtype == "bfloat16")
        and dim == 576
        and dim_v == 512
        and page_size == _BP
        and heads % _BQ == 0
        and s_q >= 1
        and not quantized
    )


def _make_kernel(
    batch: int,
    s_q: int,
    heads: int,
    dim: int,
    dim_v: int,
    page_size: int,
    num_pages: int,
    width: int,
    dtype: str,
    scale: float,
    out_scale: float,
    is_causal: bool,
    num_blocks: int,
    num_segs: int,
    fp8: bool = False,
    part_dtype: str = "float32",
):
    head_blocks = heads // _BQ
    # Phase 1: one task per KV segment, described by ``seg_info[task]``.
    tasks = num_segs
    grid = min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid
    pages_per_tile = _BK // page_size
    kchunks = dim // _KC
    dvchunks = dim_v // _DV
    scale_c = T.float32(scale)
    cache_type = "float8_e4m3fn" if fp8 else dtype
    vchunks = tuple(range(dim // 64))
    # vsstb stride: block_stride = rows + 1 (the compact-NZ pitch).  The low 16 bits
    # are a *leading* offset in the non-postupdate form; keep 0 so block 0 lands at
    # the base address (the postupdate library form uses 1 because it advances).
    nz_stride = (_ROWS + 1) << 16
    # An FP8 cache carries a per-tensor dequantization scale. It is folded into the two
    # compile-time factors instead of a second pass over the cache: the score is scaled by
    # ``scale * kv_scale`` and the output by ``kv_scale``, which is exact in float32.
    out_scale_c = T.float32(out_scale)
    # Python-level unrolled loops must iterate a container: this eager builder turns a
    # bare ``range`` in a for statement into a device-side T.serial loop.
    halves = tuple(range(_BK // _VL))
    dv_vectors = tuple(range(_DV // _VL))
    kcs = tuple(range(kchunks))
    dcs = tuple(range(dvchunks))
    pages = tuple(range(pages_per_tile))

    @T.macro
    def softmax_tile(scores_a, scores_b, probs, row_sum, valid, first):
        """Fold one 128-key score tile into the row sums and packed probabilities."""
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            packed = S.pset(16, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            lanes = S.vci(0, "int32")
            negative_infinity = S.vdup(-T.infinity("float32"), "float32", full)
            score_tiles = (scores_a, scores_b)
            masks = []
            for half in halves:
                count = T.min(_VL, T.max(0, valid - half * _VL))
                masks.append(S.vcmps(lanes, T.cast(count, "int32"), full, op="lt"))
            for row in T.serial(_ROWS):
                parts = []
                for half in halves:
                    scaled = S.vmuls(S.vld(score_tiles[half][row, 0]), scale_c, full)
                    parts.append(S.vsel(scaled, negative_infinity, masks[half]))
                # De-interleave the two 64-column halves: lane i of ``even`` is score
                # column 2*i and lane i of ``odd`` is column 2*i+1, so the even/odd
                # lanes of the narrow conversions interleave back into column order
                # 0..127 and one block scatter writes all eight 32B column groups.
                even, odd = S.vdintlv(parts[0], parts[1])
                even = S.vexp(even, full)
                odd = S.vexp(odd, full)
                total = S.vadd(S.vcadd(even, full), S.vcadd(odd, full), full)
                if first:
                    S.vsts(row_sum[row], total, one, dist="ONEPT_B32", extent=1)
                else:
                    previous = S.vld(row_sum[row], dist="BRC_B32")
                    S.vsts(
                        row_sum[row],
                        S.vadd(previous, total, full),
                        one,
                        dist="ONEPT_B32",
                        extent=1,
                    )
                merged = S.vor(
                    T.reinterpret(
                        S.vcvt(even, dtype, full, round="ROUND_R", sat=False, part=0),
                        "uint32x64",
                    ),
                    T.reinterpret(
                        S.vcvt(odd, dtype, full, round="ROUND_R", sat=False, part=1),
                        "uint32x64",
                    ),
                    full,
                )
                # One 256B store per row: the UB->L1 dual copy performs the ND->NZ
                # conversion, so the probability tile stays row-major in UB.
                S.vsts(
                    probs[row, 0],
                    T.reinterpret(merged, dtype + "x128"),
                    packed,
                    dist="NORM_B16",
                    extent=_BK,
                )

    @T.macro
    def normalize_store(acc, out_ub, result, row_sum, dst):
        """Divide one dv chunk of the accumulator by the row sums and store it."""
        T.dual_copy(acc, out_ub)
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), "float32", full)
            one = S.vdup(T.float32(1.0), "float32", full)
            for row in T.serial(_ROWS):
                divisor = S.vld(row_sum[row], dist="BRC_B32")
                positive = S.vcmps(divisor, T.float32(0.0), full, op="gt")
                safe_divisor = S.vsel(divisor, one, positive)
                for chunk in dv_vectors:
                    values = S.vld(out_ub[row, chunk * _VL])
                    normalized = S.vdiv(values, safe_divisor, full, precision="exact")
                    normalized = S.vmuls(normalized, out_scale_c, full)
                    normalized = S.vsel(normalized, zero, positive)
                    converted = S.vcvt(
                        normalized, dtype, full, round="ROUND_R", sat=False
                    )
                    S.vsts(
                        result[row, chunk * _VL],
                        converted,
                        full,
                        dist="PK_B32",
                        extent=_VL,
                    )
        T.dual_copy(result, dst)

    @T.macro
    def store_lse(row_sum, lse_ub, dst):
        with T.SimdVF():
            one = S.pset(32, "PAT_VL1")
            for row in T.serial(_ROWS):
                value = S.vln(S.vld(row_sum[row], dist="BRC_B32"))
                S.vsts(lse_ub[row], value, one, dist="ONEPT_B32", extent=1)
        T.dual_copy(lse_ub, dst)

    @T.macro
    def load_page(cache, page_row, dst, slot, kv_fp8, kv_nz):
        """Bring one cache page into its L1 slot: direct DMA, or an FP8 convert.

        FP8: each AIV takes its 32 rows of the 64-row page into UB, converts them in the
        vector unit, and scatters the 16-bit rows straight into a compact-NZ staging
        buffer (``vsstb``), which then copies to L1 without a second reorder pass.
        ``UNPK4_B8`` loads 64 fp8 bytes into every fourth byte lane so one ``vcvt`` yields
        them in order; the second ``vcvt`` + ``vpack`` gives 64 dense 16-bit lanes.
        """
        if fp8:
            T.dual_copy(cache[page_row : page_row + page_size, 0:dim], kv_fp8)
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                lanes64 = S.pset(16, "PAT_VL64")
                for row in T.serial(_ROWS):
                    for chunk in vchunks:
                        raw = S.vld(kv_fp8[row, chunk * 64], dist="UNPK4_B8")
                        wide = S.vcvt(raw, "float32", part=0)
                        cast = S.vcvt(wide, dtype, full, round="ROUND_R", sat=False)
                        packed = S.vpack(T.reinterpret(cast, "uint32x64"), 0)
                        S.vsstb(
                            T.reinterpret(packed, dtype + "x128"),
                            kv_nz[row, chunk * 64],
                            nz_stride,
                            lanes64,
                        )
            T.dual_copy(kv_nz[0:_ROWS, 0:dim], dst[slot, 0:page_size, 0:dim])
        else:
            T.copy(
                cache[page_row : page_row + page_size, 0:dim],
                dst[slot, 0:page_size, 0:dim],
            )

    @T.macro
    def gather_tile(tile, k_p0, k_p1, cache, block_table, b, kv_fp8, kv_nz):
        """Gather one two-page KV tile into its L1 slot -- DMA only, no cube work."""
        slot = tile % _SLOTS
        for page in pages:
            page_col = tile * pages_per_tile + page
            page_row = block_table[b, T.min(page_col, width - 1)] * page_size
            if fp8 or _DSPLIT == 1:
                load_page(
                    cache, page_row, (k_p0 if page == 0 else k_p1), slot, kv_fp8, kv_nz
                )
            else:
                # Same bytes, more outstanding DMA bursts: distinguishes "the gather is
                # latency bound" from "the gather is bandwidth bound".
                rows = page_size // _DSPLIT
                for h in tuple(range(_DSPLIT)):
                    T.copy(
                        cache[page_row + h * rows : page_row + (h + 1) * rows, 0:dim],
                        (k_p0 if page == 0 else k_p1)[
                            slot, h * rows : (h + 1) * rows, 0:dim
                        ],
                    )

    @T.macro
    def qk_tile(tile, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0, score_a, score_b):
        """Run one tile's whole QK out of its already-gathered L1 slot."""
        slot = tile % _SLOTS
        for kc in kcs:
            if kc == 0:
                q_cur = q_l0
            else:
                q_cur = q_l0_b
                T.copy(q_l1[0:_BQ, kc * _KC : (kc + 1) * _KC], q_l0_b)
            T.copy(k_p0[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_a, transpose_B=True, clear_accum=kc == 0)
            T.copy(k_p1[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_b, transpose_B=True, clear_accum=kc == 0)

    @T.macro
    def load_score(
        tile,
        q_l1,
        k_p0,
        k_p1,
        q_l0,
        q_l0_b,
        k_l0,
        score_a,
        score_b,
        cache,
        block_table,
        b,
        kv_fp8,
        kv_nz,
    ):
        """Gather one two-page KV tile and run its whole QK into the score accumulators."""
        slot = tile % _SLOTS
        for page in pages:
            page_col = tile * pages_per_tile + page
            page_row = block_table[b, T.min(page_col, width - 1)] * page_size
            # Each page needs its own L1 buffer: a GM->L1 ND->NZ copy cannot target
            # a row-padded destination region, so the second page cannot share the
            # first buffer at row 64.
            load_page(
                cache, page_row, (k_p0 if page == 0 else k_p1), slot, kv_fp8, kv_nz
            )
        for kc in kcs:
            if kc == 0:
                q_cur = q_l0
            else:
                q_cur = q_l0_b
                T.copy(q_l1[0:_BQ, kc * _KC : (kc + 1) * _KC], q_l0_b)
            T.copy(k_p0[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_a, transpose_B=True, clear_accum=kc == 0)
            T.copy(k_p1[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_b, transpose_B=True, clear_accum=kc == 0)

    @T.macro
    def fix_score(score_a, score_b, scores_a, scores_b):
        """L0C -> UB for one scored tile; issued before the next tile's gather."""
        if "nofix" in _A5:
            return
        T.dual_copy(score_a, scores_a)
        T.dual_copy(score_b, scores_b)

    @T.macro
    def consume_tile(
        tile,
        first,
        k_p0,
        k_p1,
        p_l1,
        p_l0_a,
        p_l0_b,
        v_l0,
        pvs,
        scores_a,
        scores_b,
        probs,
        row_sum,
        limit,
    ):
        """Softmax one already-scored tile and accumulate its PV into the fp32 L0C tiles."""
        slot = tile % _SLOTS
        valid = T.min(_BK, T.max(0, limit - tile * _BK))
        if "novec" not in _A5:
            softmax_tile(scores_a, scores_b, probs, row_sum, valid, first)
        if "nop" not in _A5:
            T.dual_copy(probs[0:_ROWS, 0:_BK], p_l1)
            T.copy(p_l1[0:_BQ, 0:_BP], p_l0_a)
            T.copy(p_l1[0:_BQ, _BP:_BK], p_l0_b)
        for dc in dcs:
            # V is the leading kv_lora_rank columns of the same cache rows, so the K
            # tiles already hold it: stage each page's chunk straight into the L0B
            # operand and accumulate both pages into the same fp32 L0C tile.
            T.copy(k_p0[slot, 0:_BP, dc * _DV : (dc + 1) * _DV], v_l0)
            T.gemm(p_l0_a, v_l0, pvs[dc], transpose_B=False, clear_accum=first)
            T.copy(k_p1[slot, 0:_BP, dc * _DV : (dc + 1) * _DV], v_l0)
            T.gemm(p_l0_b, v_l0, pvs[dc], transpose_B=False, clear_accum=False)

    @T.prim_func
    def main(
        q: T.Tensor((batch, s_q, heads, dim), dtype),
        cache: T.Tensor((num_pages * page_size, dim), cache_type),
        block_table: T.Tensor((batch, width), "int32"),
        cache_seqlens: T.Tensor((batch,), "int32"),
        seg_info: T.Tensor((num_segs, 4), "int32"),
        part_o: T.Tensor((num_segs, _BQ, dim_v), part_dtype),
        part_sum: T.Tensor((num_segs * _BQ,), "float32"),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            if fp8:
                # Nominal UB = 129.5 KiB (physical 248 KiB): the FP8 staging buffers
                # push past the Z3 default budget; every buffer's version is pinned.
                T.annotate_unlimit_memory("shared")
            q_l1 = T.alloc_l1((_BQ, dim), dtype)
            k_p0 = T.alloc_l1((_SLOTS, _BP, dim), dtype)
            k_p1 = T.alloc_l1((_SLOTS, _BP, dim), dtype)
            p_l1 = T.alloc_l1((_BQ, _BK), dtype)
            q_l0 = T.alloc_l0a((_BQ, _KC), dtype)
            q_l0_b = T.alloc_l0a((_BQ, _KC), dtype)
            p_l0_a = T.alloc_l0a((_BQ, _BP), dtype)
            p_l0_b = T.alloc_l0a((_BQ, _BP), dtype)
            k_l0 = T.alloc_l0b((_BP, _KC), dtype)
            v_l0 = T.alloc_l0b((_BP, _DV), dtype)
            score_a = T.alloc_l0c((_BQ, _BP), "float32")
            score_b = T.alloc_l0c((_BQ, _BP), "float32")
            pvs = [T.alloc_l0c((_BQ, _DV), "float32") for _ in range(dvchunks)]
            scores_a = T.alloc_shared((_ROWS, _BP), "float32")
            scores_b = T.alloc_shared((_ROWS, _BP), "float32")
            probs = T.alloc_shared((_ROWS + 1, _BK), dtype)
            out_ub = T.alloc_shared((_ROWS, _DV), "float32")
            out16 = None
            if part_dtype == "float16":
                out16 = T.alloc_shared((_ROWS, _DV), "float16")
            row_sum = T.alloc_shared((_ROWS,), "float32")
            kv_fp8 = None
            kv_nz = None
            if fp8:
                kv_fp8 = T.alloc_shared((_ROWS, dim), "float8_e4m3fn")
                kv_nz = T.alloc_shared((_ROWS + 1, dim), dtype)
                T.annotate_layout({kv_nz: make_ascend_compact_nz_layout(kv_nz)})
            versions = {
                q_l1: 1,
                k_p0: 1,
                k_p1: 1,
                p_l1: _PVER,
                q_l0: 1,
                q_l0_b: 1,
                p_l0_a: 1,
                p_l0_b: 1,
                k_l0: 1,
                v_l0: 1,
                score_a: _SVER,
                score_b: _SVER,
                scores_a: 1,
                scores_b: 1,
                probs: _PVER,
                out_ub: 1,
                row_sum: 1,
            }
            if fp8:
                versions[kv_fp8] = 1
                versions[kv_nz] = 1
            if out16 is not None:
                versions[out16] = 1
            for acc in pvs:
                versions[acc] = 1
            T.annotate_buffer_versions(versions)

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    # Segment descriptor: request, head block, first global KV tile, count.
                    request = seg_info[task, 0]
                    head_block = seg_info[task, 1]
                    tile_start = seg_info[task, 2]
                    ntiles = seg_info[task, 3]
                    head_start = head_block * _BQ
                    length = cache_seqlens[request]
                    if is_causal:
                        limit = length - s_q + 1
                    else:
                        limit = length
                    T.copy(q[request, 0, head_start : head_start + _BQ, :], q_l1)
                    T.copy(q_l1[0:_BQ, 0:_KC], q_l0)
                    # One-tile-deep software pipeline: issue tile j's fixpipe (which
                    # only depends on iteration j-1's QK) and tile j+1's gather + QK
                    # *before* tile j's softmax/PV.  The MTE1 queue is in-order and
                    # the AIC's asc_sync_wait blocks issue, so queueing the p copy
                    # (which waits for the softmax) ahead of the next tile's k copies
                    # would serialise the whole 1.38us vector chain per tile.
                    load_score(
                        tile_start, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0,
                        score_a, score_b, cache, block_table, request, kv_fp8, kv_nz
                    )
                    fix_score(score_a, score_b, scores_a, scores_b)
                    consume_tile(
                        tile_start, True, k_p0, k_p1, p_l1, p_l0_a, p_l0_b, v_l0,
                        pvs, scores_a, scores_b, probs, row_sum, limit,
                    )
                    if ntiles > 1:
                        load_score(
                            tile_start + 1, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0,
                            score_a, score_b, cache, block_table, request, kv_fp8, kv_nz
                        )
                        for tile in T.Pipelined(ntiles - 2, num_stages=_STAGES):
                            g = tile_start + tile
                            if _ORDER == "top":
                                # Even earlier: the gather only needs the L1 slot of the
                                # tile two ahead, so it can go before this tile's fixpipe.
                                gather_tile(
                                    g + 2, k_p0, k_p1, cache, block_table, request, kv_fp8, kv_nz
                                )
                            fix_score(score_a, score_b, scores_a, scores_b)
                            if _ORDER == "late":
                                # Issue the gather alone, spend the whole softmax/PV of
                                # the previous tile under it, then run the QK.  The gather
                                # is ~1.5x the cube chain per tile, so without the split
                                # the DMA is the exposed stage.
                                gather_tile(
                                    g + 2, k_p0, k_p1, cache, block_table, request, kv_fp8, kv_nz
                                )
                                consume_tile(
                                    g + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                                qk_tile(
                                    g + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b,
                                )
                            elif _ORDER == "top":
                                consume_tile(
                                    g + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                                qk_tile(
                                    g + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b,
                                )
                            else:
                                load_score(
                                    g + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b, cache, block_table,
                                    request, kv_fp8, kv_nz
                                )
                                consume_tile(
                                    g + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                        fix_score(score_a, score_b, scores_a, scores_b)
                        consume_tile(
                            tile_start + ntiles - 1, False, k_p0, k_p1, p_l1, p_l0_a,
                            p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                            row_sum, limit,
                        )
                    # Un-normalized fp32 partial: O_seg in part_o[task], row sum in
                    # part_sum[task].  The combine kernel sums the segments, divides by
                    # the summed row sum, casts and takes log().
                    for dc in dcs:
                        T.dual_copy(pvs[dc], out_ub)
                        if part_dtype == "float16":
                            # dav-950 fixpipe dual-destination cannot convert
                            # fp32->fp16, so cast in a VF pass and write fp16.
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                for out_row in T.serial(_ROWS):
                                    for chunk in dv_vectors:
                                        S.vsts(
                                            out16[out_row, chunk * _VL],
                                            S.vcvt(
                                                S.vld(out_ub[out_row, chunk * _VL]),
                                                "float16",
                                                full,
                                                round="ROUND_R",
                                                sat=False,
                                            ),
                                            full,
                                            dist="PK_B32",
                                            extent=_VL,
                                        )
                            T.dual_copy(
                                out16,
                                part_o[task, 0:_BQ, dc * _DV : (dc + 1) * _DV],
                            )
                        else:
                            T.dual_copy(
                                out_ub,
                                part_o[task, 0:_BQ, dc * _DV : (dc + 1) * _DV],
                            )
                    T.dual_copy(
                        row_sum, part_sum[task * _BQ : task * _BQ + _BQ]
                    )

    return main


@functools.lru_cache(maxsize=64)
def _compile_mla_paged_fused(
    batch: int,
    s_q: int,
    heads: int,
    dim: int,
    dim_v: int,
    page_size: int,
    num_pages: int,
    width: int,
    dtype: str,
    scale: float,
    out_scale: float,
    is_causal: bool,
    num_blocks: int,
    num_segs: int,
    fp8: bool = False,
    part_dtype: str = "float32",
):
    return tilelang.compile(
        _make_kernel(
            batch,
            s_q,
            heads,
            dim,
            dim_v,
            page_size,
            num_pages,
            width,
            dtype,
            scale,
            out_scale,
            is_causal,
            num_blocks,
            num_segs,
            fp8,
            part_dtype,
        ),
        target="ascend",
        out_idx=[5, 6],
    )


def _make_combine_kernel(
    batch: int,
    s_q: int,
    heads: int,
    dim_v: int,
    num_segs: int,
    num_out: int,
    max_seg: int,
    dtype: str,
    part_dtype: str = "float32",
):
    """Merge the fp32 partials of each output block: sum, normalize, cast, lse.

    Three blocks per 64-row output block (22 rows each, stride 21 -> 48 blocks, one
    wave on 56 AIVs; rows 21/42 are recomputed identically by two neighbours).  The
    first segment is copied straight into the accumulator, so there is no ``T.clear``
    and no extra add pass; for the 1-3 segment ragged plan the remaining segment copies
    are all issued before any vector add, so the second/third DMA overlaps the first
    add instead of serialising with it (combine-only, read-flush:
    7.7 us old -> 6.1 us no-clear/prefetch 16-row -> 6.1 us fast-div -> 5.5 us here;
    bit-identical to the 16-row prefetch variant).  The reciprocal uses the hardware
    SFU division (``ftz_true``): it is ~0.5 us faster and changes the bf16 output by at
    most 1.953e-3 vs the correctly-rounded division (probe_combine_variant.py), while
    ``lse`` is unchanged.  A 4-segment (generic) plan keeps the old clear + serial-add
    loop.
    """
    head_blocks = heads // _BQ
    rows = _COMBINE_ROWS
    blocks_per_out = _COMBINE_BLOCKS_PER_OUT
    grid = num_out * blocks_per_out
    chunks = tuple(range(dim_v // _VL))

    @T.prim_func
    def main(
        part_o: T.Tensor((num_segs, _BQ, dim_v), part_dtype),
        part_sum: T.Tensor((num_segs * _BQ,), "float32"),
        merge_idx: T.Tensor((num_out, max_seg), "int32"),
        merge_cnt: T.Tensor((num_out,), "int32"),
        out: T.Tensor((batch, s_q, heads, dim_v), dtype),
        lse: T.Tensor((batch * s_q * heads,), "float32"),
    ):
        with T.Kernel(grid) as bx:
            out_id = bx // blocks_per_out
            row0 = (bx % blocks_per_out) * _COMBINE_ROW_STRIDE
            acc = T.alloc_shared((rows, dim_v), "float32")
            buf = T.alloc_shared((rows, dim_v), "float32")
            sums = T.alloc_shared((rows,), "float32")
            sbuf = T.alloc_shared((rows,), "float32")
            outs = T.alloc_shared((rows, dim_v), dtype)
            lse_ub = T.alloc_shared((rows,), "float32")
            cnt = merge_cnt[out_id]
            if part_dtype == "float16":
                # fp16 partials: 16-bit DMA into fp16 UB, widened in the vector pass
                # that sums the segments into the fp32 acc (part_sum stays fp32; an
                # fp16 part_sum would move lse by up to 4.4e-4 > 2e-4).
                if max_seg <= 3:
                    o0 = T.alloc_shared((rows, dim_v), "float16")
                    o1 = T.alloc_shared((rows, dim_v), "float16")
                    o2 = T.alloc_shared((rows, dim_v), "float16")
                    sbuf2 = T.alloc_shared((rows,), "float32")
                    seg0 = merge_idx[out_id, 0]
                    T.copy(part_o[seg0, row0 : row0 + rows, 0:dim_v], o0)
                    T.copy(
                        part_sum[seg0 * _BQ + row0 : seg0 * _BQ + row0 + rows], sums
                    )
                    if max_seg >= 2:
                        if cnt > 1:
                            seg1 = merge_idx[out_id, 1]
                            T.copy(part_o[seg1, row0 : row0 + rows, 0:dim_v], o1)
                            T.copy(
                                part_sum[
                                    seg1 * _BQ + row0 : seg1 * _BQ + row0 + rows
                                ],
                                sbuf,
                            )
                    if max_seg >= 3:
                        if cnt > 2:
                            seg2 = merge_idx[out_id, 2]
                            T.copy(part_o[seg2, row0 : row0 + rows, 0:dim_v], o2)
                            T.copy(
                                part_sum[
                                    seg2 * _BQ + row0 : seg2 * _BQ + row0 + rows
                                ],
                                sbuf2,
                            )
                    if cnt == 1:
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            for r in T.serial(rows):
                                for chunk in chunks:
                                    S.vsts(
                                        acc[r, chunk * _VL],
                                        S.vcvt(
                                            S.vld(
                                                o0[r, chunk * _VL],
                                                dist="UNPK_B16",
                                            ),
                                            "float32",
                                            full,
                                            part=0,
                                        ),
                                        full,
                                    )
                    else:
                        if cnt == 2:
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vcvt(
                                                    S.vld(
                                                        o0[r, chunk * _VL],
                                                        dist="UNPK_B16",
                                                    ),
                                                    "float32",
                                                    full,
                                                    part=0,
                                                ),
                                                S.vcvt(
                                                    S.vld(
                                                        o1[r, chunk * _VL],
                                                        dist="UNPK_B16",
                                                    ),
                                                    "float32",
                                                    full,
                                                    part=0,
                                                ),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vld(sums[r], dist="BRC_B32"),
                                            S.vld(sbuf[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                        else:
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vadd(
                                                    S.vcvt(
                                                        S.vld(
                                                            o0[r, chunk * _VL],
                                                            dist="UNPK_B16",
                                                        ),
                                                        "float32",
                                                        full,
                                                        part=0,
                                                    ),
                                                    S.vcvt(
                                                        S.vld(
                                                            o1[r, chunk * _VL],
                                                            dist="UNPK_B16",
                                                        ),
                                                        "float32",
                                                        full,
                                                        part=0,
                                                    ),
                                                    full,
                                                ),
                                                S.vcvt(
                                                    S.vld(
                                                        o2[r, chunk * _VL],
                                                        dist="UNPK_B16",
                                                    ),
                                                    "float32",
                                                    full,
                                                    part=0,
                                                ),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vadd(
                                                S.vld(sums[r], dist="BRC_B32"),
                                                S.vld(sbuf[r], dist="BRC_B32"),
                                                full,
                                            ),
                                            S.vld(sbuf2[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                else:
                    o = T.alloc_shared((rows, dim_v), "float16")
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        one = S.pset(32, "PAT_VL1")
                        zero = S.vdup(T.float32(0.0), "float32", full)
                        for r in T.serial(rows):
                            for chunk in chunks:
                                S.vsts(acc[r, chunk * _VL], zero, full)
                            S.vsts(sums[r], zero, one, dist="ONEPT_B32", extent=1)
                    for i in T.serial(max_seg):
                        if i < merge_cnt[out_id]:
                            seg = merge_idx[out_id, i]
                            T.copy(part_o[seg, row0 : row0 + rows, 0:dim_v], o)
                            T.copy(
                                part_sum[
                                    seg * _BQ + row0 : seg * _BQ + row0 + rows
                                ],
                                sbuf,
                            )
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vld(acc[r, chunk * _VL]),
                                                S.vcvt(
                                                    S.vld(
                                                        o[r, chunk * _VL],
                                                        dist="UNPK_B16",
                                                    ),
                                                    "float32",
                                                    full,
                                                    part=0,
                                                ),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vld(sums[r], dist="BRC_B32"),
                                            S.vld(sbuf[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
            else:
                if max_seg <= 3:
                    buf2 = T.alloc_shared((rows, dim_v), "float32")
                    sbuf2 = T.alloc_shared((rows,), "float32")
                    seg0 = merge_idx[out_id, 0]
                    T.copy(part_o[seg0, row0 : row0 + rows, 0:dim_v], acc)
                    T.copy(
                        part_sum[seg0 * _BQ + row0 : seg0 * _BQ + row0 + rows],
                        sums,
                    )
                    if max_seg >= 2:
                        if cnt > 1:
                            seg1 = merge_idx[out_id, 1]
                            T.copy(part_o[seg1, row0 : row0 + rows, 0:dim_v], buf)
                            T.copy(
                                part_sum[seg1 * _BQ + row0 : seg1 * _BQ + row0 + rows],
                                sbuf,
                            )
                    if max_seg >= 3:
                        if cnt > 2:
                            seg2 = merge_idx[out_id, 2]
                            T.copy(part_o[seg2, row0 : row0 + rows, 0:dim_v], buf2)
                            T.copy(
                                part_sum[seg2 * _BQ + row0 : seg2 * _BQ + row0 + rows],
                                sbuf2,
                            )
                    if max_seg >= 2:
                        if cnt > 1:
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vld(acc[r, chunk * _VL]),
                                                S.vld(buf[r, chunk * _VL]),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vld(sums[r], dist="BRC_B32"),
                                            S.vld(sbuf[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                    if max_seg >= 3:
                        if cnt > 2:
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vld(acc[r, chunk * _VL]),
                                                S.vld(buf2[r, chunk * _VL]),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vld(sums[r], dist="BRC_B32"),
                                            S.vld(sbuf2[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
                else:
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        one = S.pset(32, "PAT_VL1")
                        zero = S.vdup(T.float32(0.0), "float32", full)
                        for r in T.serial(rows):
                            for chunk in chunks:
                                S.vsts(acc[r, chunk * _VL], zero, full)
                            S.vsts(sums[r], zero, one, dist="ONEPT_B32", extent=1)
                    for i in T.serial(max_seg):
                        if i < merge_cnt[out_id]:
                            seg = merge_idx[out_id, i]
                            T.copy(part_o[seg, row0 : row0 + rows, 0:dim_v], buf)
                            T.copy(
                                part_sum[seg * _BQ + row0 : seg * _BQ + row0 + rows],
                                sbuf,
                            )
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                one = S.pset(32, "PAT_VL1")
                                for r in T.serial(rows):
                                    for chunk in chunks:
                                        S.vsts(
                                            acc[r, chunk * _VL],
                                            S.vadd(
                                                S.vld(acc[r, chunk * _VL]),
                                                S.vld(buf[r, chunk * _VL]),
                                                full,
                                            ),
                                            full,
                                        )
                                    S.vsts(
                                        sums[r],
                                        S.vadd(
                                            S.vld(sums[r], dist="BRC_B32"),
                                            S.vld(sbuf[r], dist="BRC_B32"),
                                            full,
                                        ),
                                        one,
                                        dist="ONEPT_B32",
                                        extent=1,
                                    )
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                zero = S.vdup(T.float32(0.0), "float32", full)
                onef = S.vdup(T.float32(1.0), "float32", full)
                neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
                for r in T.serial(rows):
                    divisor = S.vld(sums[r], dist="BRC_B32")
                    positive = S.vcmps(divisor, T.float32(0.0), full, op="gt")
                    safe = S.vsel(divisor, onef, positive)
                    # One reciprocal per row instead of a division per value chunk;
                    # hardware SFU division, see the accuracy note above.
                    inverse = S.vdiv(onef, safe, full, precision="ftz_true")
                    for chunk in chunks:
                        values = S.vld(acc[r, chunk * _VL])
                        normalized = S.vmul(values, inverse, full)
                        normalized = S.vsel(normalized, zero, positive)
                        converted = S.vcvt(
                            normalized, dtype, full, round="ROUND_R", sat=False
                        )
                        S.vsts(
                            outs[r, chunk * _VL],
                            converted,
                            full,
                            dist="PK_B32",
                            extent=_VL,
                        )
                    S.vsts(
                        lse_ub[r],
                        S.vsel(S.vln(divisor), neg_inf, positive),
                        one,
                        dist="ONEPT_B32",
                        extent=1,
                    )
            request = out_id // head_blocks
            head_block = out_id % head_blocks
            head_start = head_block * _BQ + row0
            T.copy(outs, out[request, 0, head_start : head_start + rows, 0:dim_v])
            T.copy(
                lse_ub,
                lse[
                    request * s_q * heads + head_start : request * s_q * heads
                    + head_start + rows
                ],
            )

    return main


@functools.lru_cache(maxsize=16)
def _compile_combine(
    batch: int,
    s_q: int,
    heads: int,
    dim_v: int,
    num_segs: int,
    num_out: int,
    max_seg: int,
    dtype: str,
    part_dtype: str = "float32",
):
    return tilelang.compile(
        _make_combine_kernel(
            batch, s_q, heads, dim_v, num_segs, num_out, max_seg, dtype, part_dtype
        ),
        target="ascend",
        out_idx=[4, 5],
    )


def _split_tiles(tiles: int) -> list[int]:
    """Static split of one task's KV tiles into <=7-tile segments.

    The four counts of the ragged case use the splits the probe measured
    (20 -> 7+7+6, 16 -> 7+5+4, 14 -> 7+7, 8 -> 4+4); anything else is split evenly.
    """
    if tiles in _STATIC_SPLIT:
        return list(_STATIC_SPLIT[tiles])
    if tiles <= _MAX_SEG_TILES:
        return [tiles]
    nseg = (tiles + _MAX_SEG_TILES - 1) // _MAX_SEG_TILES
    base, rem = divmod(tiles, nseg)
    return [base + (1 if i < rem else 0) for i in range(nseg)]


def build_plan(lengths, heads, s_q=1, is_causal=True):
    """Build the split-KV schedule and merge table for one call.

    Returns ``None`` when the shape cannot be scheduled with the measured plan (the op
    then falls back to v5fp8).  For the ragged lengths the schedule is exactly the probe's:
    32 segments, grid 28, two steps, tasks 0..3 = 6,6,4,4 and 28..31 = 1,1,3,3 so every
    core holds <= 7 KV tiles.
    """
    if s_q != 1 or not is_causal or heads % _BQ:
        return None
    head_blocks = heads // _BQ
    batch = len(lengths)
    if batch <= 0:
        return None
    tasks = []
    for b, length in enumerate(lengths):
        if length <= 0:
            return None
        tiles = (int(length) + _BK - 1) // _BK
        for hb in range(head_blocks):
            start = 0
            for chunk in _split_tiles(tiles):
                tasks.append((b, hb, start, chunk))
                start += chunk
    num_segs = len(tasks)
    num_out = batch * head_blocks
    if num_segs > 2 * 28:
        return None
    segs_of_out = [[] for _ in range(num_out)]
    for idx, (b, hb, _, _) in enumerate(tasks):
        segs_of_out[b * head_blocks + hb].append(idx)
    max_seg = max(len(v) for v in segs_of_out)
    if max_seg > _MAX_SEGMENTS_PER_OUT:
        return None
    if num_segs <= 28:
        grid = num_segs
        order = list(range(num_segs))
    else:
        grid = 28
        extras = num_segs - grid
        ranked = sorted(range(num_segs), key=lambda i: (tasks[i][3], i))
        tail = sorted(ranked[:extras], key=lambda i: (tasks[i][3], i))
        taken = set(tail)
        rem = [i for i in range(num_segs) if i not in taken]
        head = []
        for e in tail:
            cap = _MAX_SEG_TILES - tasks[e][3]
            best = None
            for i in rem:
                if tasks[i][3] <= cap and (
                    best is None or tasks[i][3] > tasks[best][3]
                ):
                    best = i
            if best is None:
                return None
            head.append(best)
            rem.remove(best)
        order = head + rem + tail
    loads = [0] * grid
    for pos, ti in enumerate(order):
        loads[pos % grid] += tasks[ti][3]
    if max(loads) > _MAX_SEG_TILES:
        return None
    seg_info = [
        [tasks[ti][0], tasks[ti][1], tasks[ti][2], tasks[ti][3]] for ti in order
    ]
    pos_of = {ti: pos for pos, ti in enumerate(order)}
    merge_idx = []
    merge_cnt = []
    for segs in segs_of_out:
        row = [pos_of[ti] for ti in segs]
        merge_cnt.append(len(row))
        merge_idx.append(row + [-1] * (max_seg - len(row)))
    return {
        "seg_info": seg_info,
        "merge_idx": merge_idx,
        "merge_cnt": merge_cnt,
        "num_segs": num_segs,
        "num_out": num_out,
        "max_seg": max_seg,
        "grid": grid,
    }


class AscendMLAPagedV5Fp8SplitKKernel:
    """Split-KV paged MLA (ragged decode); every other call uses the v5fp8 kernel."""

    def __init__(
        self, dtype, dim, dim_v, page_size, s_q, is_causal, sm_scale, cache_dtype=None
    ):
        self.dtype = dtype
        self.fp8 = cache_dtype == torch.float8_e4m3fn
        self.dim, self.dim_v = dim, dim_v
        self.page_size, self.s_q = page_size, s_q
        self.is_causal = is_causal
        self.scale = dim**-0.5 if sm_scale is None else sm_scale
        self._compiled = {}
        self._combine = {}
        self._plans = {}
        # The unmodified specialization: handles every call the split plan does not.
        self._base = AscendMLAPagedV5Fp8Kernel(
            dtype, dim, dim_v, page_size, s_q, is_causal, sm_scale, cache_dtype
        )

    @classmethod
    def for_call(cls, call) -> "AscendMLAPagedV5Fp8SplitKKernel | None":
        if call.dtype == torch.float16:
            dtype = "float16"
        elif call.dtype == torch.bfloat16:
            dtype = "bfloat16"
        else:
            return None
        split = (
            call.s_q == 1
            and call.heads == 128
            and call.dim == 576
            and call.dim_v == 512
            and call.page_size == _BP
            and call.is_causal
            and call.cache_dtype in (None, call.dtype)
        )
        if not split:
            return AscendMLAPagedV5Fp8Kernel.for_call(call)
        return cls(
            call.dtype,
            call.dim,
            call.dim_v,
            call.page_size,
            call.s_q,
            call.is_causal,
            call.sm_scale,
            call.cache_dtype,
        )

    def _plan_tensors(self, lengths, device, batch, width, num_pages):
        key = (tuple(lengths), batch, width, num_pages)
        cached = self._plans.get(key)
        if cached is not None:
            return cached
        plan = build_plan(lengths, 128)
        if plan is None:
            return None
        seg_info = torch.tensor(plan["seg_info"], dtype=torch.int32, device=device)
        merge_idx = torch.tensor(plan["merge_idx"], dtype=torch.int32, device=device)
        merge_cnt = torch.tensor(plan["merge_cnt"], dtype=torch.int32, device=device)
        cached = (plan, seg_info, merge_idx, merge_cnt)
        self._plans[key] = cached
        return cached

    def forward(self, q, kv_cache, block_table, cache_seqlens, kv_scale=None):
        if kv_scale is not None or kv_cache.dtype != q.dtype:
            return self._base.forward(q, kv_cache, block_table, cache_seqlens, kv_scale)
        batch, s_q, heads, dim = q.shape
        num_pages, page_size, _ = kv_cache.shape
        width = int(block_table.shape[1])
        if not (
            batch == 8
            and s_q == 1
            and heads == 128
            and self.dim_v == 512
            and page_size == _BP
            and self.is_causal
            and width == 40
            and num_pages == 1024
        ):
            return self._base.forward(q, kv_cache, block_table, cache_seqlens, kv_scale)
        lengths = cache_seqlens.detach().cpu().tolist()
        payload = self._plan_tensors(lengths, q.device, batch, width, num_pages)
        if payload is None:
            return self._base.forward(q, kv_cache, block_table, cache_seqlens, kv_scale)
        plan, seg_info, merge_idx, merge_cnt = payload
        dtype = _DTYPE[16 if q.dtype == torch.float16 else 32]
        part_dtype = (
            "float16"
            if os.environ.get(_FP16P_ENV, "0").strip().lower() not in ("", "0")
            else "float32"
        )
        key = (
            batch,
            s_q,
            heads,
            dim,
            self.dim_v,
            page_size,
            num_pages,
            width,
            dtype,
            float(self.scale),
            1.0,
            bool(self.is_causal),
            calibrated_cube_blocks(),
            plan["num_segs"],
            False,
            part_dtype,
        )
        compiled = self._compiled.get(key)
        if compiled is None:
            compiled = _compile_mla_paged_fused(*key)
            self._compiled[key] = compiled
        ckey = (
            batch,
            s_q,
            heads,
            self.dim_v,
            plan["num_segs"],
            plan["num_out"],
            plan["max_seg"],
            dtype,
            part_dtype,
        )
        combine = self._combine.get(ckey)
        if combine is None:
            combine = _compile_combine(*ckey)
            self._combine[ckey] = combine
        part_o, part_sum = compiled(
            q.contiguous(),
            kv_cache.reshape(-1, dim).contiguous(),
            block_table.contiguous(),
            cache_seqlens.contiguous(),
            seg_info,
        )
        out, lse = combine(part_o, part_sum, merge_idx, merge_cnt)
        return out, lse.reshape(batch, s_q, heads)


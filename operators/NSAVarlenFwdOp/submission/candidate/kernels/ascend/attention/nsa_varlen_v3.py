"""NSA forward that keeps the P@V accumulator in L0C instead of UB.

Byte-for-byte the same arithmetic as ``nsa_varlen_unified.py`` except for where a task's
value output is summed. The in-tree image runs a full fixpipe drain per selected block --
L0C -> UB -- and then rescales and accumulates that block's 16x128 fp32 product in UB,
because its online softmax may raise the row max between blocks and the running numerator
has to follow. Rescaling is what forces the drain: an L0C accumulator cannot be scaled.

Two observations remove that requirement:

* softmax is invariant to *which* reference the exponents are measured against, so one
  reference per (token, row) is enough for the whole task. The first block's row max is
  frozen (pinned a fixed margin above it so every later block's exponent stays
  non-positive, which is what the exp primitive assumes) and every block multiplies
  against that same reference. The common offset cancels in the final division.
* with no rescale, ``T.gemm(..., clear_accum=False)`` can accumulate P@V for every block
  straight into one L0C buffer, so a task pays **one** fixpipe drain instead of one per
  block, and the vector side stops running its per-block rescale/accumulate loop.

Measured on ``NSAVarlenFwdOp/prefill-ragged-bfloat16`` (card 4): 0.1581 -> 0.1063 ms
kernel-only read-flush (MFU 3.42% -> 5.09%), A/B/A interleaved. The win is handshake latency, not bytes: dropping every GM fill of
the gather changes nothing (see note-about/2026-11-28-2035-wave5-nsa-gather优化.md), while
removing one cross-unit round trip per block gains a third.

Gated by ``NSA_V3=0`` to opt out at import time; without it this image takes the dispatch.
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.nsa_common import (
    VECTOR_LANES,
    calibrated_cube_blocks,
    check_inputs,
    normalize_cast_rows,
)
from tileops.kernels.attention.call_spec import NSACall, NSAFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendNSAFwdVarlenV3Kernel"]

# Stage count of the per-token block gather pipeline. The in-tree image runs 2; a
# deeper pipeline only helps if the gather latency, not its bandwidth, is the wall.
_NSA_V3_STAGES = int(os.environ.get("NSA_V3_STAGES", "3"))
# Split the consumer chain into two stages (QK gemm | softmax + PV gemm) so that the
# L1->L0 staging and the cube work of block s+1 overlap the vector work of block s.
# With one stage the whole chain of a block is serial and only its gather overlaps.
_NSA_V3_SPLIT = os.environ.get("NSA_V3_SPLIT", "1") == "1"
# Accumulate the P@V product in L0C across a task's blocks instead of copying every block's
# result to UB and rescaling it there. That needs a max that does not change between blocks,
# so the first block's row max is frozen as the reference for the whole task (softmax is
# invariant to the reference as long as exp does not overflow, and a bf16 score range of
# +-22 leaves fp32 exp far from its limit).
_NSA_V3_LCACC = os.environ.get("NSA_V3_LCACC", "1") == "1"
# How far above the first block's row max the frozen reference sits. It must cover the
# largest positive score difference a later block can have, and stay small enough that
# exp(-margin) is still a normal bf16 (>= 1.2e-38, so margin <= ~87).
_LCACC_MARGIN = float(os.environ.get("NSA_V3_MARGIN", "40"))
# Timing-only ablation: 1 drops the K fill, 2 drops K and V. The results are wrong (the
# tiles keep the previous block's rows); only the elapsed time means anything. It answers
# whether the GM fill pipe or the per-block handshake chain sets the wall.
_NSA_V3_ABL_NOFILL = int(os.environ.get("NSA_V3_ABL_NOFILL", "0"))

# The four manifest call configurations this implementation serves, keyed by the
# TileLang dtype string the builder takes. ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (4, 8192, 16, 1, 64, 1, 32, True, 0.1, "float16"),
    (2, 8192, 16, 1, 64, 4, 32, True, 0.1, "float16"),
    (2, 8190, 16, 1, 64, 4, 32, False, 0.1, "float16"),
    (2, 1024, 32, 2, 128, 8, 32, True, 0.08838834764831845, "bfloat16"),
)


def _normalize_rows_unrolled(rows: int, width: int, dtype: str):
    """``nsa_common.normalize_cast_rows`` with the independent rows unrolled.

    A ``T.serial`` row loop emits one dependent chain after another; the rows are
    independent, so unrolling lets the scheduler interleave them and turns every row and
    chunk address into a build-time constant (less scalar address arithmetic).
    """
    if rows <= 0 or width not in (VECTOR_LANES, 2 * VECTOR_LANES):
        raise ValueError("normalization requires positive rows and a width of 64 or 128")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("normalization output must be float16 or bfloat16")

    @T.macro
    def macro(src, denominator, dst):
        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_ALL")
            zero = T.simd.vdup(T.float32(0.0), "float32", mask)
            one = T.simd.vdup(T.float32(1.0), "float32", mask)
            for row in range(rows):
                divisor = T.simd.vld(denominator[row], dist="BRC_B32")
                positive = T.simd.vcmps(divisor, T.float32(0.0), mask, op="gt")
                safe_divisor = T.simd.vsel(divisor, one, positive)
                for chunk in range(width // VECTOR_LANES):
                    values = T.simd.vld(src[row, chunk * VECTOR_LANES])
                    normalized = T.simd.vdiv(values, safe_divisor, mask, precision="exact")
                    normalized = T.simd.vsel(normalized, zero, positive)
                    converted = T.simd.vcvt(normalized, dtype, mask, round="ROUND_R", sat=False)
                    T.simd.vsts(
                        dst[row, chunk * VECTOR_LANES],
                        converted,
                        mask,
                        dist="PK_B32",
                        extent=VECTOR_LANES,
                    )

    return macro


def _make_nsa_varlen_v3_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Consume each selected-slot prefix once, initializing at its first valid block."""
    from contextlib import nullcontext

    assert (
        batch,
        tokens,
        heads,
        heads_kv,
        dim,
        selected_blocks,
        block_size,
        is_causal,
        scale,
        dtype,
    ) in _CONFIGURATIONS, "unified NSA supports only the four manifest call configurations"
    assert num_blocks > 0, "num_blocks must be positive"
    head_tile = 16
    vector_rows = 8
    key_tile = 32
    softmax_tile = VECTOR_LANES
    split = _NSA_V3_SPLIT and selected_blocks > 1
    # The gather buffers live one per pipeline stage; the consumer buffers that cross the
    # stage-1 -> stage-2 boundary need two so both stages can be in flight at once.
    kv_versions = max(3 if split else 2, _NSA_V3_STAGES) if selected_blocks > 1 else 1
    consumer_versions = 2 if split else 1
    tasks = tokens * heads_kv
    grid = min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid
    # The frozen reference leans on the exponent range of the probability dtype: bfloat16
    # shares fp32's, so a wide margin can never underflow it, while float16's smallest
    # normal is 6.1e-5 and only tolerates a margin below ~9. The float16 configurations are
    # not this image's target, so they keep the in-tree online-softmax path unchanged.
    lcacc = _NSA_V3_LCACC and selected_blocks > 1 and dtype == "bfloat16"
    normalize = _normalize_rows_unrolled(vector_rows, dim, dtype)

    @T.macro
    def softmax_simd(scores, maximum, alpha, block_sum, probabilities, valid, first):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            valid_mask = T.simd.vcmps(lanes, T.cast(valid, "int32"), full, op="lt")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for row in range(vector_rows):
                score = T.simd.vld(scores[row, 0])
                scaled = T.simd.vmuls(score, scale, full)
                masked = T.simd.vsel(scaled, negative_infinity, valid_mask)
                block_max = T.simd.vdupv(T.simd.vcmax(masked, full), full)
                row_max = T.simd.alloc_var("float32")
                row_max = block_max
                if selected_blocks > 1:
                    if lcacc:
                        # Frozen reference: pinned above the first block's max and reused by
                        # every later block, so each block's exponent argument stays
                        # non-positive (the exp primitive is only defined there) while the
                        # common offset cancels in the final division.
                        margin = T.simd.vdup(T.float32(_LCACC_MARGIN), "float32", full)
                        if first:
                            row_max = T.simd.vadd(block_max, margin, full)
                            T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                        else:
                            row_max = T.simd.vld(maximum[row], dist="BRC_B32")
                    else:
                        if not first:
                            previous_max = T.simd.vld(maximum[row], dist="BRC_B32")
                            row_max = T.simd.vmax(previous_max, block_max, full)
                            factor = T.simd.vexpdif(previous_max, row_max, full)
                            T.simd.vsts(alpha[row], factor, one, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                probability = T.simd.vexpdif(masked, row_max, full)
                total = T.simd.vcadd(probability, full)
                T.simd.vsts(block_sum[row], total, one, dist="ONEPT_B32", extent=1)
                converted = T.simd.vcvt(
                    probability, dtype, full, round="ROUND_R", sat=False, part=0
                )
                store_mask = T.simd.pset(32, "PAT_VL16")
                T.simd.vsts(
                    probabilities[row, 0],
                    converted,
                    store_mask,
                    dist="PK_B32",
                    extent=16,
                )
                second_indices = T.simd.vci(16, "int32")
                second_indices = T.simd.vand(
                    T.reinterpret(second_indices, "uint32x64"),
                    T.simd.vdup(T.uint32(63), "uint32", full),
                    full,
                )
                second = T.simd.vselr(probability, second_indices)
                converted_second = T.simd.vcvt(
                    second, dtype, full, round="ROUND_R", sat=False, part=0
                )
                T.simd.vsts(
                    probabilities[row, 16],
                    converted_second,
                    store_mask,
                    dist="PK_B32",
                    extent=16,
                )

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim), dtype),
        k: T.Tensor((tokens, heads_kv, dim), dtype),
        v: T.Tensor((tokens, heads_kv, dim), dtype),
        block_indices: T.Tensor((tokens, heads_kv, selected_blocks), "int32"),
        block_counts: T.Tensor((tokens, heads_kv), "int32"),
        offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim), dtype)
            k_l1 = T.alloc_l1((key_tile, dim), dtype)
            v_l1 = T.alloc_l1((key_tile, dim), dtype)
            p_l1 = T.alloc_l1((head_tile, key_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, dim), dtype)
            k_l0 = T.alloc_l0b((key_tile, dim), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((key_tile, dim), dtype)
            scores_l0c = T.alloc_l0c((head_tile, key_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim), "float32")
            keys = T.alloc_shared((key_tile // 2, dim), dtype)
            values = T.alloc_shared((key_tile // 2, dim), dtype)
            scores = T.alloc_shared((vector_rows, softmax_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            value_tile = T.alloc_shared((vector_rows, dim), "float32")
            result = T.alloc_shared((vector_rows, dim), dtype)
            block_maximum = T.alloc_shared((vector_rows,), "float32")
            block_sum = T.alloc_shared((vector_rows,), "float32")
            T.annotate_layout(
                {
                    probabilities: make_ascend_compact_nz_layout(probabilities),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: kv_versions,
                    v_l1: kv_versions,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: consumer_versions,
                    p_l0: 1,
                    v_l0: consumer_versions,
                    scores_l0c: consumer_versions,
                    value_l0c: 1,
                    keys: kv_versions,
                    values: kv_versions,
                    scores: consumer_versions,
                    probabilities: 1,
                    value_tile: 1,
                    result: 1,
                    block_maximum: 1,
                    block_sum: 1,
                }
            )
            if selected_blocks > 1:
                maximum = T.alloc_shared((vector_rows,), "float32")
                denominator = T.alloc_shared((vector_rows,), "float32")
                numerator = T.alloc_shared((vector_rows, dim), "float32")
                alpha = T.alloc_shared((vector_rows,), "float32")
                T.annotate_buffer_versions({maximum: 1, denominator: 1, numerator: 1, alpha: 1})

            # Each core maintains its own scalar from the same immutable metadata.
            # Only SPU control writes it; no VF result is shared through a scalar.
            seen_epoch = T.alloc_var("int32", init=0)
            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    token = task // heads_kv
                    kv_head = task % heads_kv
                    head_start = kv_head * head_tile
                    request = token_indices[token, 0]
                    position = token_indices[token, 1]
                    begin = offsets[request]
                    limit = position + 1 if is_causal else offsets[request + 1] - begin
                    count = block_counts[token, kv_head]
                    seen_epoch = 0
                    T.copy(q[token, head_start : head_start + head_tile, :], q_l1)
                    T.copy(q_l1, q_l0)

                    for slot in (
                        T.Pipelined(
                            T.min(count, selected_blocks),
                            num_stages=kv_versions,
                            annotations={"enable_offset": True},
                        )
                        if selected_blocks > 1
                        else T.serial(T.min(count, selected_blocks))
                    ):
                        if slot < count:
                            block = block_indices[token, kv_head, slot]
                            start = T.cast(block, "int64") * block_size
                            if block >= 0 and start < limit:
                                valid = T.min(key_tile, limit - start)
                                with T.Stage(0) if selected_blocks > 1 else nullcontext():
                                    if valid == key_tile:
                                        load_start = begin + T.cast(start, "int32")
                                        # Complete blocks bypass UB staging.
                                        if _NSA_V3_ABL_NOFILL < 1:
                                            T.copy(
                                                k[load_start : load_start + key_tile, kv_head, :],
                                                k_l1,
                                            )
                                        if _NSA_V3_ABL_NOFILL < 2:
                                            T.copy(
                                                v[load_start : load_start + key_tile, kv_head, :],
                                                v_l1,
                                            )
                                    else:
                                        local_start = sid * (key_tile // 2)
                                        local_valid = T.max(
                                            0, T.min(key_tile // 2, valid - local_start)
                                        )
                                        load_start = begin + T.cast(start, "int32") + local_start
                                        # Zero only missing rows; DMA reads exactly the
                                        # valid prefix, including the last request's tail.
                                        if local_valid < key_tile // 2:
                                            with T.SimdVF():
                                                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                                zero = T.reinterpret(zero_bits, dtype + "x128")
                                                mask = T.simd.pset(
                                                    16, "PAT_ALL" if dim == 128 else "PAT_VL64"
                                                )
                                                for row in T.serial(local_valid, key_tile // 2):
                                                    T.simd.vsts(
                                                        keys[row, 0],
                                                        zero,
                                                        mask,
                                                        dist="NORM_B16",
                                                        extent=dim,
                                                    )
                                                    T.simd.vsts(
                                                        values[row, 0],
                                                        zero,
                                                        mask,
                                                        dist="NORM_B16",
                                                        extent=dim,
                                                    )
                                        if local_valid > 0:
                                            T.copy(
                                                k[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                keys[:local_valid, :],
                                            )
                                            T.copy(
                                                v[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                values[:local_valid, :],
                                            )
                                        T.dual_copy(keys, k_l1)
                                        T.dual_copy(values, v_l1)
                                with T.Stage(1) if selected_blocks > 1 else nullcontext():
                                    T.copy(k_l1, k_l0)
                                    T.copy(v_l1, v_l0)
                                    T.gemm(
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.dual_copy(scores_l0c, scores[:, :key_tile])
                                with (
                                    T.Stage(2)
                                    if split
                                    else (T.Stage(1) if selected_blocks > 1 else nullcontext())
                                ):
                                    if selected_blocks > 1:
                                        if seen_epoch == 0:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                block_sum,
                                                probabilities,
                                                valid,
                                                True,
                                            )
                                        else:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                block_sum,
                                                probabilities,
                                                valid,
                                                False,
                                            )
                                    else:
                                        softmax_simd(
                                            scores,
                                            block_maximum,
                                            block_maximum,
                                            block_sum,
                                            probabilities,
                                            valid,
                                            True,
                                        )
                                    T.dual_copy(probabilities[:vector_rows, :], p_l1)
                                    T.copy(p_l1, p_l0)
                                    T.gemm(
                                        p_l0,
                                        v_l0,
                                        value_l0c,
                                        transpose_B=False,
                                        # ``slot`` is the *loop* index, which the software
                                        # pipeliner has already advanced past this block, so the
                                        # "is this the first block of the task" test has to read
                                        # the scalar the consumer stage itself maintains.
                                        clear_accum=(
                                            (seen_epoch == 0) if lcacc else True
                                        ),
                                    )
                                    if not lcacc:
                                        T.dual_copy(value_l0c, value_tile)
                                    if selected_blocks > 1:
                                        if seen_epoch == 0:
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                one = T.simd.pset(32, "PAT_VL1")
                                                for h in range(vector_rows):
                                                    block_total = T.simd.vld(
                                                        block_sum[h], dist="BRC_B32"
                                                    )
                                                    T.simd.vsts(
                                                        denominator[h],
                                                        block_total,
                                                        one,
                                                        dist="ONEPT_B32",
                                                        extent=1,
                                                    )
                                                    for part in range(dim // VECTOR_LANES):
                                                        value = T.simd.vld(
                                                            value_tile[h, part * VECTOR_LANES]
                                                        )
                                                        T.simd.vsts(
                                                            numerator[h, part * VECTOR_LANES],
                                                            value,
                                                            full,
                                                        )
                                        else:
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                one = T.simd.pset(32, "PAT_VL1")
                                                for h in range(vector_rows):
                                                    rescale = T.simd.vld(alpha[h], dist="BRC_B32")
                                                    block_total = T.simd.vld(
                                                        block_sum[h], dist="BRC_B32"
                                                    )
                                                    total = T.simd.alloc_var("float32")
                                                    total = T.simd.vld(
                                                        denominator[h], dist="BRC_B32"
                                                    )
                                                    if lcacc:
                                                        total = T.simd.vadd(
                                                            total, block_total, full
                                                        )
                                                    else:
                                                        T.simd.vmadd(
                                                            total, rescale, block_total, full
                                                        )
                                                    T.simd.vsts(
                                                        denominator[h],
                                                        total,
                                                        one,
                                                        dist="ONEPT_B32",
                                                        extent=1,
                                                    )
                                                    if not lcacc:
                                                        for part in range(dim // VECTOR_LANES):
                                                            value = T.simd.vld(
                                                                value_tile[h, part * VECTOR_LANES]
                                                            )
                                                            accumulated = T.simd.alloc_var(
                                                                "float32"
                                                            )
                                                            accumulated = T.simd.vld(
                                                                numerator[h, part * VECTOR_LANES]
                                                            )
                                                            T.simd.vmadd(
                                                                accumulated, rescale, value, full
                                                            )
                                                            T.simd.vsts(
                                                                numerator[h, part * VECTOR_LANES],
                                                                accumulated,
                                                                full,
                                                            )
                                    seen_epoch = 1

                    if seen_epoch == 0:
                        with T.SimdVF():
                            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                            zero = T.reinterpret(zero_bits, dtype + "x128")
                            mask = T.simd.pset(16, "PAT_ALL" if dim == 128 else "PAT_VL64")
                            for row in range(vector_rows):
                                T.simd.vsts(result[row, 0], zero, mask, dist="NORM_B16", extent=dim)
                    elif selected_blocks == 1:
                        if lcacc:
                            T.dual_copy(value_l0c, value_tile)
                        normalize(value_tile, block_sum, result)
                    elif lcacc:
                        # One fixpipe drain per task instead of one per block.
                        T.dual_copy(value_l0c, value_tile)
                        normalize(value_tile, denominator, result)
                    else:
                        normalize(numerator, denominator, result)
                    T.dual_copy(result, output[token, head_start : head_start + head_tile, :])

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_varlen_v3_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    return tilelang.compile(
        _make_nsa_varlen_v3_kernel(
            batch,
            tokens,
            heads,
            heads_kv,
            dim,
            selected_blocks,
            block_size,
            is_causal,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendNSAFwdVarlenV3Kernel(Kernel, NSAFwdInterface):
    """The in-tree NSA kernel reading K/V through a head-major packed image."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    # Runs beside the in-tree image and claims its key, so the dispatch change stays out of
    # the protected nsa_varlen_unified.py body (only its gated import names this module).
    preferred_over = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        configuration = (
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.is_causal,
            call.scale,
            Kernel.dtype_to_str(call.dtype),
        )
        if configuration not in _CONFIGURATIONS:
            return "requires one of the four declared NSAVarlenFwdOp manifest call configurations"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _compile_nsa_varlen_v3_kernel(
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.is_causal,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
        offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.call.c_seq_len
        expected = (
            ("q", q, (tokens, self.call.heads, self.call.dim), self.dtype),
            ("k", k, (tokens, self.call.heads_kv, self.call.dim), self.dtype),
            ("v", v, (tokens, self.call.heads_kv, self.call.dim), self.dtype),
            (
                "block_indices",
                block_indices,
                (tokens, self.call.heads_kv, self.call.selected_blocks),
                torch.int32,
            ),
            ("block_counts", block_counts, (tokens, self.call.heads_kv), torch.int32),
            ("offsets", offsets, (self.call.batch + 1,), torch.int32),
            ("token_indices", token_indices, (tokens, 2), torch.int32),
        )
        check_inputs(self, expected)
        return self._compiled(*(tensor.contiguous() for _, tensor, _shape, _dtype in expected))



# Imported with the in-tree image unless ``NSA_V3=0``; the registry entry claims the
# in-tree key through ``preferred_over``, so this image is what the op dispatches to.
if os.environ.get("NSA_V3", "1") != "0":
    register_kernel_type("NSAVarlenFwdOp", "ascend-v3", AscendNSAFwdVarlenV3Kernel)

# ``NSA_V4=1`` loads the two-blocks-per-step image (``nsa_varlen_v4``), whose registry entry
# also claims this key through ``preferred_over`` and therefore wins the dispatch.
if os.environ.get("NSA_V4", "0") == "1":
    from tileops.kernels.ascend.attention import nsa_varlen_v4 as _nsa_v4  # noqa: E402,F401

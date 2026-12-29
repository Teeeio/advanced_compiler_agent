"""Ascend 950 chunked ungated delta-rule forward, one block per (batch, head, V tile).

The algorithm is the differentiable forward of
workloads.linear_attention.deltanet.deltanet_differentiable_fwd_torch, carried out per
chunk in fp32 with the state kept on the vector unit:

    Gram = kc @ kc^T ; A = I + tril(beta[:, None] * Gram, -1) ; A_inv = A^-1
    wc = A_inv @ (kc * beta[:, None]) ; uc = A_inv @ (vc * beta[:, None])
    v_new = uc - wc @ h
    o_c = qc @ h + tril(qc @ kc^T) @ v_new
    h = h + kc^T @ v_new

Each block owns one (batch, head) and a dim_v / tiles-wide column slice of the state, so
the V tiles are independent and only the K-side preparation (Gram, the unit-lower
triangular inverse and wc) is repeated across them. The inverse is the column sweep
X[i, :] = e_i - sum_{m < i} A[i, m] * X[m, :]: lane j owns column j of X and marches down
the rows on its own, so no cross-lane traffic is needed.

Every contraction keeps four independent accumulators per output element. The reduction
lengths are compile-time constants, so the split is exact; one dependency chain per FMA
was what made the unrolled-by-one form four times slower.
"""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkFwdKernel"]

# One block's UB on dav-3510 holds 216 KiB; the fp32 working set is kept under this
# budget, the remainder covering the compiler's own staging.
_UB_BUDGET_BYTES = 168 * 1024

# SIMT lanes emulated on one AI vector core. Measured on a 64x64x64 fp32 tile: 89 us per
# matmul at 128 lanes, 45 us at 256.
_THREADS = 256

# Independent accumulators per output element, i.e. the reduction unroll. Measured on a
# 64x64x64 fp32 tile at 256 lanes: 89 us per matmul at 1, 20 us at 4 and 15 us at 8; 512
# lanes at 8 buys one more microsecond and idles lanes on the 64-wide sweeps.
_ACCUM_WIDTH = 8


def _accum_width(*lengths: int) -> int:
    """The widest unroll whose split is exact for every reduction length."""
    for width in (_ACCUM_WIDTH, 4, 2, 1):
        if all(length % width == 0 for length in lengths):
            return width
    return 1


def _v_tile_count(chunk_size: int, dim_k: int, dim_v: int) -> int:
    """The fewest V tiles whose fp32 working set fits one block's UB budget.

    Args:
        chunk_size: Chunk length C.
        dim_k: Key width DK.
        dim_v: Value width DV.

    Returns:
        A divisor of dim_v.

    Raises:
        ValueError: No tiling of dim_v fits the budget.
    """
    for tiles in (1, 2, 4, 8, 16):
        if dim_v % tiles:
            continue
        tile_v = dim_v // tiles
        working = (
            4
            * (
                2 * chunk_size * dim_k  # qc, kc
                + 3 * chunk_size * tile_v  # vc, uc, v_new
                + 2 * chunk_size * chunk_size  # Gram/A, A_inv
                + chunk_size * dim_k  # wc
                + dim_k * tile_v  # the state slice
            )
            + 2 * chunk_size  # the beta staging buffer
        )
        if working <= _UB_BUDGET_BYTES:
            return tiles
    raise ValueError(
        f"the delta-rule forward working set does not fit UB at DK={dim_k}, DV={dim_v}, "
        f"C={chunk_size}"
    )


@functools.lru_cache(maxsize=32)
def _fwd_kernel(
    batch: int,
    heads: int,
    seq_len: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
):
    """Compile the forward for one call shape; the recurrence walks the chunks in order."""
    num_chunks = seq_len // chunk_size
    block_c = chunk_size
    tiles = _v_tile_count(block_c, dim_k, dim_v)
    tile_v = dim_v // tiles
    blocks = batch * heads * tiles
    step_k = _accum_width(dim_k, block_c)
    rows_k = dim_k // step_k
    rows_c = block_c // step_k

    @T.prim_func
    def main(
        q: T.Tensor((batch, heads, seq_len, dim_k), dtype),
        k: T.Tensor((batch, heads, seq_len, dim_k), dtype),
        v: T.Tensor((batch, heads, seq_len, dim_v), dtype),
        beta: T.Tensor((batch, heads, seq_len), dtype),
        o: T.Tensor((batch, heads, seq_len, dim_v), dtype),
        S: T.Tensor((batch, heads, num_chunks + 1, dim_k, dim_v), "float32"),
        Aw: T.Tensor((batch, heads, seq_len, block_c), dtype),
        Au: T.Tensor((batch, heads, seq_len, block_c), dtype),
        w: T.Tensor((batch, heads, seq_len, dim_k), dtype),
        u: T.Tensor((batch, heads, seq_len, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            batch_index = bx // (heads * tiles)
            head_index = bx // tiles % heads
            v_offset = bx % tiles * tile_v

            q_f = T.alloc_shared((block_c, dim_k), "float32")
            k_f = T.alloc_shared((block_c, dim_k), "float32")
            v_f = T.alloc_shared((block_c, tile_v), "float32")
            step = T.alloc_shared((block_c,), dtype)
            gram = T.alloc_shared((block_c, block_c), "float32")
            ainv = T.alloc_shared((block_c, block_c), "float32")
            w_f = T.alloc_shared((block_c, dim_k), "float32")
            u_f = T.alloc_shared((block_c, tile_v), "float32")
            v_new = T.alloc_shared((block_c, tile_v), "float32")
            state = T.alloc_shared((dim_k, tile_v), "float32")

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(dim_k, tile_v):
                    state[i, j] = 0.0

            for chunk in T.serial(num_chunks):
                row = chunk * block_c
                T.copy(beta[batch_index, head_index, row : row + block_c], step)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(block_c, dim_k):
                        q_f[i, j] = T.cast(q[batch_index, head_index, row + i, j], "float32")
                        k_f[i, j] = T.cast(k[batch_index, head_index, row + i, j], "float32")
                    # The boundary state this chunk starts from.
                    for i, j in T.Parallel(dim_k, tile_v):
                        S[batch_index, head_index, chunk, i, v_offset + j] = state[i, j]
                    # Gram = kc @ kc^T, only its strictly lower part is used.
                    for i, j in T.Parallel(block_c, block_c):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for m in T.serial(rows_k):
                            for q in T.unroll(step_k):
                                part[q] = part[q] + k_f[i, m * step_k + q] * k_f[j, m * step_k + q]
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        gram[i, j] = total
                    # A = I + tril(beta * Gram, -1): unit lower triangular.
                    for i, j in T.Parallel(block_c, block_c):
                        gram[i, j] = T.if_then_else(
                            i > j,
                            T.cast(step[i], "float32") * gram[i, j],
                            T.if_then_else(i == j, 1.0, 0.0),
                        )
                    # A_inv by the column sweep; lane j owns column j.
                    for i in T.serial(block_c):
                        for j in T.Parallel(block_c):
                            acc = T.alloc_var("float32")
                            acc = T.if_then_else(i == j, 1.0, 0.0)
                            for m in T.serial(block_c):
                                acc = acc - T.if_then_else(m < i, gram[i, m] * ainv[m, j], 0.0)
                            ainv[i, j] = acc
                    # Both saved inverse matrices hold A_inv.
                    for i, j in T.Parallel(block_c, block_c):
                        Aw[batch_index, head_index, row + i, j] = T.cast(ainv[i, j], dtype)
                        Au[batch_index, head_index, row + i, j] = T.cast(ainv[i, j], dtype)
                    # wc = A_inv @ (kc * beta)
                    for i, d in T.Parallel(block_c, dim_k):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for m in T.serial(rows_c):
                            for q in T.unroll(step_k):
                                part[q] = (
                                    part[q]
                                    + ainv[i, m * step_k + q]
                                    * k_f[m * step_k + q, d]
                                    * T.cast(step[m * step_k + q], "float32")
                                )
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        w_f[i, d] = total
                        w[batch_index, head_index, row + i, d] = T.cast(total, dtype)
                    # attn = tril(qc @ kc^T), reusing the Gram tile.
                    for i, j in T.Parallel(block_c, block_c):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for d in T.serial(rows_k):
                            for q in T.unroll(step_k):
                                part[q] = part[q] + q_f[i, d * step_k + q] * k_f[j, d * step_k + q]
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        gram[i, j] = T.if_then_else(j <= i, total, 0.0)
                    # Everything below only touches this block's V slice.
                    for i, j in T.Parallel(block_c, tile_v):
                        v_f[i, j] = T.cast(
                            v[batch_index, head_index, row + i, v_offset + j], "float32"
                        )
                    # uc = A_inv @ (vc * beta)
                    for i, j in T.Parallel(block_c, tile_v):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for m in T.serial(rows_c):
                            for q in T.unroll(step_k):
                                part[q] = (
                                    part[q]
                                    + ainv[i, m * step_k + q]
                                    * v_f[m * step_k + q, j]
                                    * T.cast(step[m * step_k + q], "float32")
                                )
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        u_f[i, j] = total
                        u[batch_index, head_index, row + i, v_offset + j] = T.cast(total, dtype)
                    # v_new = uc - wc @ h
                    for i, j in T.Parallel(block_c, tile_v):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for d in T.serial(rows_k):
                            for q in T.unroll(step_k):
                                part[q] = part[q] + w_f[i, d * step_k + q] * state[d * step_k + q, j]
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        v_new[i, j] = u_f[i, j] - total
                    # o = qc @ h + attn @ v_new
                    for i, j in T.Parallel(block_c, tile_v):
                        readout = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            readout[q] = 0.0
                        for d in T.serial(rows_k):
                            for q in T.unroll(step_k):
                                readout[q] = (
                                    readout[q] + q_f[i, d * step_k + q] * state[d * step_k + q, j]
                                )
                        intra = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            intra[q] = 0.0
                        for m in T.serial(rows_c):
                            for q in T.unroll(step_k):
                                intra[q] = (
                                    intra[q]
                                    + gram[i, m * step_k + q] * v_new[m * step_k + q, j]
                                )
                        readout_sum = T.alloc_var("float32")
                        readout_sum = 0.0
                        intra_sum = T.alloc_var("float32")
                        intra_sum = 0.0
                        for q in T.unroll(step_k):
                            readout_sum = readout_sum + readout[q]
                            intra_sum = intra_sum + intra[q]
                        o[batch_index, head_index, row + i, v_offset + j] = T.cast(
                            readout_sum + intra_sum, dtype
                        )
                    # h = h + kc^T @ v_new
                    for i, j in T.Parallel(dim_k, tile_v):
                        part = T.alloc_local((step_k,), "float32")
                        for q in T.unroll(step_k):
                            part[q] = 0.0
                        for m in T.serial(rows_c):
                            for q in T.unroll(step_k):
                                part[q] = part[q] + k_f[m * step_k + q, i] * v_new[m * step_k + q, j]
                        total = T.alloc_var("float32")
                        total = 0.0
                        for q in T.unroll(step_k):
                            total = total + part[q]
                        state[i, j] = state[i, j] + total

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(dim_k, tile_v):
                    S[batch_index, head_index, num_chunks, i, v_offset + j] = state[i, j]

    return tilelang.compile(main, target="ascend", out_idx=[4, 5, 6, 7, 8, 9])


class AscendDeltaNetChunkFwdKernel(Kernel, DeltaNetChunkFwdInterface):
    """Chunked ungated delta rule forward with the state held on the vector unit."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if call.seq_len % call.chunk_size:
            return (
                f"requires seq_len divisible by chunk_size, got {call.seq_len} and "
                f"{call.chunk_size}"
            )
        try:
            _v_tile_count(call.chunk_size, call.dim_k, call.dim_v)
        except ValueError as error:
            return str(error)
        return super().refusal(call)

    def __init__(self, call: DeltaNetChunkCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _fwd_kernel(
            call.batch,
            call.heads,
            call.seq_len,
            call.chunk_size,
            call.dim_k,
            call.dim_v,
            self.dtype_str,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        self._require_devices(q=q, k=k, v=v, beta=beta)
        return self._compiled(q, k, v, beta)


register_kernel_type("DeltaNetChunkFwdOp", "ascend", AscendDeltaNetChunkFwdKernel)

# The v2 rewrite (chunk-parallel prepare + sequential state walk, all tiles moved by DMA)
# takes the dispatch wherever its own refusal lets it, and leaves the calls it declines
# (dim_k or dim_v above its UB budget) to the kernel above.
from tileops.kernels.ascend.linear_attention import deltanet_chunk_v2  # noqa: E402,F401

# The v4 rewrite puts the two Cube phases (the serial state walk and the parallel readout)
# behind v2's preparation; it takes the dispatch wherever its own refusal lets it and leaves
# the rest to v2 and the kernel above.
from tileops.kernels.ascend.linear_attention import deltanet_chunk_v4  # noqa: E402,F401

# 2026-12-15: the walk's state recurrence h_t = (I - k_t^T w_t) h_{t-1} + k_t^T u_t is
# independent across the V (dv) columns, so the walk can be split over dv and run on more
# blocks.  The box has 28 AIC and the walk's grid is batch*heads = 8, so splitting dv in
# 2 gives grid 16 -- a single wave (32 would be 28+4 two waves, measured slower).
# Measured: 2.2019 -> 2.1161 ms (-3.9%), bit-identical, gates 11 passed; the segment
# table shows walk 558.0 -> 473.0 us (-15.2%).  k=8 violates the Cube 16-column width.
import os as _os  # noqa: E402

_os.environ.setdefault("CVGQA_DN_SPLITV", "2")
from tileops.kernels.ascend.linear_attention import deltanet_chunk_v6  # noqa: E402,F401

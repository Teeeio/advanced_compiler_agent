"""Ascend 950 chunked ungated delta-rule forward, v2: chunk-parallel prepare + state walk.

The v1 kernel built one block per (batch, head) and produced every output through
element-at-a-time global stores. v2 splits the same recurrence into two kernels that both
move their tiles with DMAs:

``_prep``
    One block per (batch, head, chunk), so the grid is ``B * H * NC`` wide (2048 on the
    ``train-16k`` case, against 8 for v1) and every block is independent: the strictly lower
    Gram, the unit lower triangular inverse by the column sweep, then ``w = A_inv (beta k)``
    and ``u = A_inv (beta v)``. It writes ``Aw = Au = A_inv``, ``w`` and ``u``.

``_walk``
    One block per (batch, head, dim_v tile). Only this part is sequential in the chunks; it
    owns a dim_v / tiles-wide state slice, so a narrower tile buys blocks. Per chunk it
    forms the causal ``q k^T``, ``v_new = u - w h``, ``o = q h + attn v_new`` and
    ``h += k^T v_new``, and stores the chunk-boundary state ``S``.

Every contraction keeps four independent accumulators per output element; the reduction
lengths are compile-time constants so the split is exact. All contractions are written in
the ``a[i, k] * b[k, j]`` form (``k`` is staged transposed) so that the lane-varying index
only ever walks a contiguous row of the right operand: the v1 form read two rows per lane
and paid a 64-way bank conflict on every load.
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

try:
    from tilelang.language.eager import macro
except ImportError:  # pragma: no cover - only the Ascend toolchain ships it
    macro = None

__all__ = ["AscendDeltaNetChunkV2Kernel"]

# SIMT lanes emulated on one AI vector core, as in v1.
_THREADS = 256
# Independent accumulators along the reduction, i.e. the FMA dependency break.
_ACCUM = 4
# Value columns per state slice in the walk kernel. The narrow state products lose more to
# load overhead than the extra blocks buy: on the 4k case a 16-wide tile (32 blocks) walks
# the chunks in 39.3 ms against 61.7 ms for an 8-wide one (64 blocks) and 58.0 ms for the
# full 64-wide state (8 blocks).
_WALK_TILE_V = 16
# Largest dim_k / dim_v whose fp32 working sets fit one block's UB budget.
_MAX_DIM = 64

# The two contractions a chunk needs, as TileLang macros: ``dst = a @ b`` and
# ``dst += a @ b``. Lanes are laid out as ``(row, j)``, so the lane-varying index ``j``
# walks a contiguous row of *b* and the *a* operand is uniform across every lane of one
# row. The v1 kernel's form -- one dot product per output element with both operands
# addressed through the lane index -- paid a 64-way bank conflict on every load.
_macro = (lambda f: f) if macro is None else macro


@_macro
def _mm_tile(dst, a, b, m: int, n: int, k: int):
    """``dst = a @ b`` with a 4x4 output tile per lane (measured 3.2x the row form)."""
    for ii, jj in T.Parallel(m // 4, n // 4):
        p = T.alloc_local((16,), "float32")
        for q in T.unroll(16):
            p[q] = 0.0
        for kk in T.serial(k):
            for di in T.unroll(4):
                for dj in T.unroll(4):
                    p[di * 4 + dj] = p[di * 4 + dj] + a[ii * 4 + di, kk] * b[kk, jj * 4 + dj]
        for di in T.unroll(4):
            for dj in T.unroll(4):
                dst[ii * 4 + di, jj * 4 + dj] = p[di * 4 + dj]


@_macro
def _mma_tile(dst, a, b, m: int, n: int, k: int):
    """``dst += a @ b`` with a 4x4 output tile per lane."""
    for ii, jj in T.Parallel(m // 4, n // 4):
        p = T.alloc_local((16,), "float32")
        for q in T.unroll(16):
            p[q] = 0.0
        for kk in T.serial(k):
            for di in T.unroll(4):
                for dj in T.unroll(4):
                    p[di * 4 + dj] = p[di * 4 + dj] + a[ii * 4 + di, kk] * b[kk, jj * 4 + dj]
        for di in T.unroll(4):
            for dj in T.unroll(4):
                dst[ii * 4 + di, jj * 4 + dj] = dst[ii * 4 + di, jj * 4 + dj] + p[di * 4 + dj]


@_macro
def _mm_row(dst, a, b, m: int, n: int, k: int):
    """``dst = a @ b`` with lanes laid out as ``(row, j)``; the narrow fallback."""
    rows = _THREADS // n
    for block in T.serial(m // rows):
        for row, j in T.Parallel(rows, n):
            part = T.alloc_local((_ACCUM,), "float32")
            for q in T.unroll(_ACCUM):
                part[q] = 0.0
            for kk in T.serial(k // _ACCUM):
                for q in T.unroll(_ACCUM):
                    part[q] = (
                        part[q]
                        + a[block * rows + row, kk * _ACCUM + q] * b[kk * _ACCUM + q, j]
                    )
            total = T.alloc_var("float32")
            total = 0.0
            for q in T.unroll(_ACCUM):
                total = total + part[q]
            dst[block * rows + row, j] = total


@_macro
def _mma_row(dst, a, b, m: int, n: int, k: int):
    """``dst += a @ b`` with lanes laid out as ``(row, j)``; the narrow fallback."""
    rows = _THREADS // n
    for block in T.serial(m // rows):
        for row, j in T.Parallel(rows, n):
            part = T.alloc_local((_ACCUM,), "float32")
            for q in T.unroll(_ACCUM):
                part[q] = 0.0
            for kk in T.serial(k // _ACCUM):
                for q in T.unroll(_ACCUM):
                    part[q] = (
                        part[q]
                        + a[block * rows + row, kk * _ACCUM + q] * b[kk * _ACCUM + q, j]
                    )
            total = T.alloc_var("float32")
            total = 0.0
            for q in T.unroll(_ACCUM):
                total = total + part[q]
            dst[block * rows + row, j] = dst[block * rows + row, j] + total


def _mm(dst, a, b, m: int, n: int, k: int):
    """Emit ``dst[i, j] = sum_k a[i, k] * b[k, j]`` in the fastest form this shape takes."""
    if n % 4 == 0 and m % 4 == 0 and (m // 4) * (n // 4) == _THREADS:
        _mm_tile(dst, a, b, m, n, k)
    else:
        _mm_row(dst, a, b, m, n, k)


def _mma(dst, a, b, m: int, n: int, k: int):
    """Emit ``dst[i, j] += sum_k a[i, k] * b[k, j]`` in the fastest form this shape takes."""
    if n % 4 == 0 and m % 4 == 0 and (m // 4) * (n // 4) == _THREADS:
        _mma_tile(dst, a, b, m, n, k)
    else:
        _mma_row(dst, a, b, m, n, k)


@_macro
def _inverse_lower(ainv, gram, c: int):
    """Invert the unit lower triangular ``I + gram`` into *ainv* by the column sweep.

    ``gram`` holds the strictly lower ``beta * k k^T`` and zeros everywhere else, so the
    sweep ``X[i, :] = e_i - sum_m gram[i, m] X[m, :]`` needs no row predicate: every ``m``
    at or above ``i`` contributes a zero.
    """
    for i in T.serial(c):
        for j in T.Parallel(c):
            part = T.alloc_local((_ACCUM,), "float32")
            for q in T.unroll(_ACCUM):
                part[q] = 0.0
            for m in T.serial(c // _ACCUM):
                for q in T.unroll(_ACCUM):
                    part[q] = part[q] - gram[i, m * _ACCUM + q] * ainv[m * _ACCUM + q, j]
            total = T.alloc_var("float32")
            total = 0.0
            for q in T.unroll(_ACCUM):
                total = total + part[q]
            ainv[i, j] = T.if_then_else(i == j, total + 1.0, total)


def _check_mm(m: int, n: int, k: int) -> None:
    """Reject a product that neither the tiled nor the row lane layout can take."""
    if n % 4 == 0 and m % 4 == 0 and (m // 4) * (n // 4) == _THREADS:
        return
    rows = _THREADS // n
    if 1 <= rows and n * rows == _THREADS and m % rows == 0 and k % _ACCUM == 0:
        return
    raise ValueError(f"cannot lay a {m}x{n}x{k} product on {_THREADS} lanes")



@functools.lru_cache(maxsize=32)
def _prep_kernel(
    heads: int,
    num_chunks: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
):
    """Compile the chunk-parallel preparation: Aw, Au, w and u for every chunk at once."""
    c = chunk_size
    blocks = heads * num_chunks
    _check_mm(c, c, dim_k)
    _check_mm(c, dim_k, c)
    _check_mm(c, dim_v, c)

    @T.prim_func
    def main(
        k: T.Tensor((heads, num_chunks * c, dim_k), dtype),
        v: T.Tensor((heads, num_chunks * c, dim_v), dtype),
        beta: T.Tensor((heads, num_chunks * c), dtype),
        Aw: T.Tensor((heads, num_chunks * c, c), dtype),
        Au: T.Tensor((heads, num_chunks * c, c), dtype),
        w: T.Tensor((heads, num_chunks * c, dim_k), dtype),
        u: T.Tensor((heads, num_chunks * c, dim_v), dtype),
        w32: T.Tensor((heads, num_chunks * c, dim_k), "float32"),
        u32: T.Tensor((heads, num_chunks * c, dim_v), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            head = bx // num_chunks
            row = (bx % num_chunks) * c

            k_st = T.alloc_shared((c, dim_k), dtype)
            v_st = T.alloc_shared((c, dim_v), dtype)
            b_st = T.alloc_shared((c,), dtype)
            k_f = T.alloc_shared((c, dim_k), "float32")  # beta * k
            kt = T.alloc_shared((dim_k, c), "float32")  # k^T
            v_f = T.alloc_shared((c, dim_v), "float32")  # beta * v
            gram = T.alloc_shared((c, c), "float32")
            ainv = T.alloc_shared((c, c), "float32")
            w_f = T.alloc_shared((c, dim_k), "float32")
            u_f = T.alloc_shared((c, dim_v), "float32")

            with T.SimtVF(threads=_THREADS):
                T.copy(k[head, row : row + c, 0:dim_k], k_st)
                T.copy(v[head, row : row + c, 0:dim_v], v_st)
                T.copy(beta[head, row : row + c], b_st)
                for i, d in T.Parallel(c, dim_k):
                    value = T.alloc_var("float32")
                    value = T.cast(k_st[i, d], "float32")
                    kt[d, i] = value
                    k_f[i, d] = value * T.cast(b_st[i], "float32")
                for i, d in T.Parallel(c, dim_v):
                    v_f[i, d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
                # Strictly lower beta * (k k^T); the diagonal stays zero for the sweep.
                _mm(gram, k_f, kt, c, c, dim_k)
                for i, j in T.Parallel(c, c):
                    gram[i, j] = T.if_then_else(j < i, gram[i, j], 0.0)
                # Zero the inverse first: the sweep reads ainv[m, :] for every m, and the
                # rows at or below i are still unwritten there. The strictly lower gram
                # zeroes their contribution, but 0 * NaN is NaN -- leaving it out made the
                # same case pass and fail across runs, depending on the stale UB contents.
                for i, j in T.Parallel(c, c):
                    ainv[i, j] = 0.0
                _inverse_lower(ainv, gram, c)
                _mm(w_f, ainv, k_f, c, dim_k, c)
                _mm(u_f, ainv, v_f, c, dim_v, c)
                # Every global write is an explicit lane store. A T.copy out of a shared
                # buffer is an asynchronous MTE3 read of that buffer, and the next staging
                # pass may overwrite it before the copy retires: that race produced
                # nondeterministic NaN on this box (the same case passed and failed across
                # three runs). The walk needs w and u at full width, so they are published
                # as fp32 as well -- rounding them to the output dtype on the way through
                # HBM costs the delta rule enough of its contraction to matter at 16k.
                for i, j in T.Parallel(c, c):
                    Aw[head, row + i, j] = T.cast(ainv[i, j], dtype)
                    Au[head, row + i, j] = T.cast(ainv[i, j], dtype)
                for i, d in T.Parallel(c, dim_k):
                    w[head, row + i, d] = T.cast(w_f[i, d], dtype)
                    w32[head, row + i, d] = w_f[i, d]
                for i, d in T.Parallel(c, dim_v):
                    u[head, row + i, d] = T.cast(u_f[i, d], dtype)
                    u32[head, row + i, d] = u_f[i, d]

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=32)
def _walk_kernel(
    heads: int,
    num_chunks: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    tile_v: int,
    dtype: str,
):
    """Compile the sequential state walk: o out of place, S in place."""
    c = chunk_size
    tiles = dim_v // tile_v
    blocks = heads * tiles
    _check_mm(c, c, dim_k)
    _check_mm(c, tile_v, dim_k)
    _check_mm(c, tile_v, c)
    _check_mm(dim_k, tile_v, c)

    @T.prim_func
    def main(
        k: T.Tensor((heads, num_chunks * c, dim_k), dtype),
        q: T.Tensor((heads, num_chunks * c, dim_k), dtype),
        w32: T.Tensor((heads, num_chunks * c, dim_k), "float32"),
        u32: T.Tensor((heads, num_chunks * c, dim_v), "float32"),
        o: T.Tensor((heads, num_chunks * c, dim_v), dtype),
        S: T.Tensor((heads, num_chunks + 1, dim_k, dim_v), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            head = bx // tiles
            v_off = (bx % tiles) * tile_v

            q_st = T.alloc_shared((c, dim_k), dtype)
            k_st = T.alloc_shared((c, dim_k), dtype)
            u_st = T.alloc_shared((c, tile_v), "float32")
            q_f = T.alloc_shared((c, dim_k), "float32")
            kt = T.alloc_shared((dim_k, c), "float32")
            w_f = T.alloc_shared((c, dim_k), "float32")
            gram = T.alloc_shared((c, c), "float32")
            v_new = T.alloc_shared((c, tile_v), "float32")
            o_f = T.alloc_shared((c, tile_v), "float32")
            state = T.alloc_shared((dim_k, tile_v), "float32")

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(dim_k, tile_v):
                    state[i, j] = 0.0
                for chunk in T.serial(num_chunks):
                    row = chunk * c
                    T.copy(q[head, row : row + c, 0:dim_k], q_st)
                    T.copy(k[head, row : row + c, 0:dim_k], k_st)
                    T.copy(w32[head, row : row + c, 0:dim_k], w_f)
                    T.copy(u32[head, row : row + c, v_off : v_off + tile_v], u_st)
                    for i, d in T.Parallel(c, dim_k):
                        q_f[i, d] = T.cast(q_st[i, d], "float32")
                        kt[d, i] = T.cast(k_st[i, d], "float32")
                    # The chunk-boundary state this chunk starts from.
                    for i, j in T.Parallel(dim_k, tile_v):
                        S[head, chunk, i, v_off + j] = state[i, j]
                    # attn = tril(q k^T)
                    _mm(gram, q_f, kt, c, c, dim_k)
                    for i, j in T.Parallel(c, c):
                        gram[i, j] = T.if_then_else(j <= i, gram[i, j], 0.0)
                    # v_new = u - w h
                    _mm(v_new, w_f, state, c, tile_v, dim_k)
                    for i, j in T.Parallel(c, tile_v):
                        v_new[i, j] = u_st[i, j] - v_new[i, j]
                    # o = q h + attn v_new
                    _mm(o_f, q_f, state, c, tile_v, dim_k)
                    _mma(o_f, gram, v_new, c, tile_v, c)
                    for i, j in T.Parallel(c, tile_v):
                        o[head, row + i, v_off + j] = T.cast(o_f[i, j], dtype)
                    # h = h + k^T v_new
                    _mma(state, kt, v_new, dim_k, tile_v, c)
                for i, j in T.Parallel(dim_k, tile_v):
                    S[head, num_chunks, i, v_off + j] = state[i, j]

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendDeltaNetChunkV2Kernel(Kernel, DeltaNetChunkFwdInterface):
    """Chunked ungated delta rule forward in a chunk-parallel prepare plus a state walk."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        if call.seq_len % call.chunk_size:
            return (
                f"requires seq_len divisible by chunk_size, got {call.seq_len} and "
                f"{call.chunk_size}"
            )
        if call.dim_k > _MAX_DIM or call.dim_v > _MAX_DIM:
            return (
                f"v2 keeps its fp32 working set in UB up to dim_k = dim_v = {_MAX_DIM}, got "
                f"{call.dim_k} and {call.dim_v}"
            )
        if call.dim_v % _WALK_TILE_V:
            return f"requires dim_v divisible by {_WALK_TILE_V}, got {call.dim_v}"
        return super().refusal(call)

    def __init__(self, call: DeltaNetChunkCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._heads = call.batch * call.heads
        self._chunks = call.seq_len // call.chunk_size
        self._prep = _prep_kernel(
            self._heads,
            self._chunks,
            call.chunk_size,
            call.dim_k,
            call.dim_v,
            self.dtype_str,
        )
        tile_v = _WALK_TILE_V
        while tile_v > call.dim_v or call.dim_v % tile_v:
            tile_v //= 2
        self._walk = _walk_kernel(
            self._heads,
            self._chunks,
            call.chunk_size,
            call.dim_k,
            call.dim_v,
            tile_v,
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
        call = self.call
        flat = self._heads
        qk_shape = (flat, call.seq_len, call.dim_k)
        v_shape = (flat, call.seq_len, call.dim_v)
        k2 = k.reshape(qk_shape)
        q2 = q.reshape(qk_shape)
        v2 = v.reshape(v_shape)
        b2 = beta.reshape((flat, call.seq_len))

        Aw, Au, w, u, w32, u32 = self._prep(k2, v2, b2)
        S = torch.empty(
            (flat, self._chunks + 1, call.dim_k, call.dim_v),
            dtype=torch.float32,
            device=q.device,
        )
        o = self._walk(k2, q2, w32, u32, S)
        head_shape = (call.batch, call.heads)
        return (
            o.view(*head_shape, call.seq_len, call.dim_v),
            S.view(*head_shape, self._chunks + 1, call.dim_k, call.dim_v),
            Aw.view(*head_shape, call.seq_len, call.chunk_size),
            Au.view(*head_shape, call.seq_len, call.chunk_size),
            w.view(*head_shape, call.seq_len, call.dim_k),
            u.view(*head_shape, call.seq_len, call.dim_v),
        )


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v2", AscendDeltaNetChunkV2Kernel)

"""Whole-row Amax schedules for the two small-output R42 cases."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from stream import _stream_segment, _stream_finish
from writeback import _wb_long


@T.macro
def _planes(X, Y, row, batch: int):
    x = T.alloc_shared((1, batch, 4096), "float16")
    partial = T.alloc_shared((4, batch, 128), "int16")
    y = T.alloc_shared((batch, 16), "float16")
    T.annotate_buffer_versions({x: 2})
    for step in T.Pipelined(4, num_stages=2):
        T.copy(X[step : step + 1, row : row + batch, :], x)
        _stream_segment(x, partial, step, batch, 1, 4096, "float16")
    _stream_finish(partial, y, 1, batch, 4, "float16")
    T.copy(y[:, :1], Y[row : row + batch, :], l2_cache_ctrl=0)


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype, variant) not in {
        (64, 32768, "bfloat16", "spread"),
        (128, 16384, "float16", "spread"),
        (128, 16384, "float16", "even"),
    }:
        raise ValueError("unsupported whole-row Amax schedule")

    if rows == 64:
        @T.prim_func
        def long_rows(X: T.Tensor((1, 64, 32768), dtype), Y: T.Tensor((64, 1), dtype)):
            with T.Kernel(56) as bx:
                y = T.alloc_shared((2, 16), dtype)
                if bx < 8:
                    x = T.alloc_shared((1, 1, 32768), dtype)
                    T.annotate_buffer_versions({x: 2})
                    for step in T.Pipelined(2, num_stages=2):
                        row = bx * 2 + step
                        T.copy(X[:, row : row + 1, :], x)
                        _wb_long(x, y, step, 1, False)
                    T.copy(y[:, :1], Y[bx * 2 : bx * 2 + 2, :], l2_cache_ctrl=0)
                else:
                    single = T.alloc_shared((1, 1, 32768), dtype)
                    T.copy(X[:, bx + 8 : bx + 9, :], single)
                    _wb_long(single, y, 0, 1, False)
                    T.copy(y[:1, :1], Y[bx + 8 : bx + 9, :], l2_cache_ctrl=0)
        return long_rows

    blocks = 56 if variant == "spread" else 43
    extra = rows - blocks * 2

    @T.prim_func
    def three_dim(X: T.Tensor((4, 128, 4096), dtype), Y: T.Tensor((128, 1), dtype)):
        with T.Kernel(blocks) as bx:
            if bx < extra:
                _planes(X, Y, bx * 3, 3)
            else:
                _planes(X, Y, bx * 2 + extra, 2)

    return three_dim


@lru_cache(maxsize=3)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    shape = (4, rows, 4096) if rows == 128 else (1, rows, cols)

    def call(x):
        return kernel(x.view(shape)).view(rows)

    return call

"""R43 schedules with a single input or output L2 hint changed."""
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from small import _reduce
from stream import _stream_segment, _stream_finish
from writeback import _wb_long


def make(rows, cols, dtype, variant):
    read, write = {"keep": ("NOTALLOC_KEEP", 0), "prefetch": ("NORMAL_PREF", 0),
                   "writehint": (0, "WBH_FV")}[variant]
    if rows == 64:
        @T.prim_func
        def main(X: T.Tensor((1, 64, 32768), dtype), Y: T.Tensor((64, 1), dtype)):
            with T.Kernel(32) as bx:
                x = T.alloc_shared((1, 1, 32768), dtype)
                y = T.alloc_shared((2, 16), dtype)
                T.annotate_buffer_versions({x: 2})
                for step in T.Pipelined(2, num_stages=2):
                    row = bx * 2 + step
                    T.copy(X[:, row : row + 1, :], x, l2_cache_ctrl=read)
                    _wb_long(x, y, step, 1, False)
                T.copy(y[:, :1], Y[bx * 2 : bx * 2 + 2, :], l2_cache_ctrl=write)
        return main

    if rows == 128:
        @T.prim_func
        def planes(X: T.Tensor((4, 128, 4096), dtype), Y: T.Tensor((128, 1), dtype)):
            with T.Kernel(32) as bx:
                x = T.alloc_shared((1, 4, 4096), dtype)
                partial = T.alloc_shared((4, 4, 128), "int16")
                y = T.alloc_shared((4, 16), dtype)
                T.annotate_buffer_versions({x: 2})
                row = bx * 4
                for step in T.Pipelined(4, num_stages=2):
                    T.copy(X[step : step + 1, row : row + 4, :], x, l2_cache_ctrl=read)
                    _stream_segment(x, partial, step, 4, 1, 4096, dtype)
                _stream_finish(partial, y, 1, 4, 4, dtype)
                T.copy(y[:, :1], Y[row : row + 4, :], l2_cache_ctrl=write)
        return planes

    @T.prim_func
    def hidden(X: T.Tensor((1, rows, cols), dtype), Y: T.Tensor((rows, 1), dtype)):
        with T.Kernel(52) as bx:
            x = T.alloc_shared((1, 8, cols), dtype)
            y = T.alloc_shared((8, 16), dtype)
            T.annotate_buffer_versions({x: 2, y: 2})
            for step in T.Pipelined(5, num_stages=2):
                row = (step * 52 + bx) * 8
                if row < rows:
                    T.copy(X[:, row : row + 8, :], x, l2_cache_ctrl=read)
                    _reduce(x, y, 8, 1, cols, dtype, True)
                    T.copy(y[:, :1], Y[row : row + 8, :], l2_cache_ctrl=write)
    return hidden


@lru_cache(maxsize=10)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])
    shape = (4, rows, 4096) if rows == 128 else (1, rows, cols)

    def call(x):
        return kernel(x.view(shape)).view(rows)

    return call

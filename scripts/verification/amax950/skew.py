"""Change row ownership or read order in the R43 two-buffer long-row Amax."""
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from writeback import _wb_long


def make(rows, cols, dtype, variant):
    if (rows, cols, dtype) != (64, 32768, "bfloat16") or variant not in ("skew", "rotate"):
        raise ValueError("unsupported long-row Amax route")
    skew = variant == "skew"
    stride = 32 if skew else 1

    @T.prim_func
    def main(X: T.Tensor((1, 64, 32768), dtype), Y: T.Tensor((64 // stride, stride), dtype)):
        with T.Kernel(32) as bx:
            x = T.alloc_shared((1, 1, 32768), dtype)
            y = T.alloc_shared((2, 16), dtype)
            T.annotate_buffer_versions({x: 2})
            first = 0 if skew else bx * 2
            col = bx if skew else 0
            for step in T.Pipelined(2, num_stages=2):
                # Odd rotate blocks read their second row first. Keep UB slots in output order.
                slot = step if skew else (step + bx) % 2
                row = (first + slot) * stride + col
                T.copy(X[:, row : row + 1, :], x)
                _wb_long(x, y, slot, 1, False)
            T.copy(y[:, :1], Y[first : first + 2, col : col + 1], l2_cache_ctrl=0)

    return main


@lru_cache(maxsize=2)
def build(rows, cols, dtype, variant):
    kernel = tilelang.compile(make(rows, cols, dtype, variant), target="ascend", out_idx=[1])

    def call(x):
        return kernel(x.view(1, rows, cols)).view(rows)

    return call

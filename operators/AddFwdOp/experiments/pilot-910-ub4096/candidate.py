"""Ascend 910B2C, FP32 [2048, 4096]. Only the UB block size varies."""

import tilelang as tl
import tilelang.language as T

__all__ = ["build"]

_M, _N = 2048, 4096


@tl.jit(out_idx=[-1])
def _add(block):
    @T.prim_func
    def main(
        A: T.Tensor((_M, _N), "float32"),
        B: T.Tensor((_M, _N), "float32"),
        C: T.Tensor((_M, _N), "float32"),
    ):
        with T.Kernel(_M * _N // (block * 2), is_npu=True) as (pid, vid):
            r = (pid * 2 + vid) // (_N // block)
            j = (pid * 2 + vid) % (_N // block) * block
            x = T.alloc_ub((1, block), "float32")
            y = T.alloc_ub((1, block), "float32")
            z = T.alloc_ub((1, block), "float32")
            with T.Scope("V"):
                T.copy(A[r, j], x)
                T.copy(B[r, j], y)
                T.barrier_all()
                T.tile.add(z, x, y)
                T.barrier_all()
                T.copy(z, C[r, j])

    return main


def build():
    baseline, candidate = _add(2048), _add(4096)
    return (lambda x, y: baseline(x, y)), (lambda x, y: candidate(x, y))

"""CPU 执行 DSL 的分块索引和数学运算，不代替真实编译与 NPU 测试。"""
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import amax, amax_tile
else:
    import amax
    import amax_tile


class TileAmaxTest(unittest.TestCase):
    def test_frozen_workloads_and_alignment(self):
        self.assertEqual(amax_tile.OP, amax.OP)
        self.assertIs(amax_tile.inputs, amax.inputs)
        self.assertIs(amax_tile.check, amax.check)
        self.assertEqual(amax_tile.CASES, {c: dict(x, backend="tilelang") for c, x in amax.CASES.items()})
        for case, cfg in amax_tile.CASES.items():
            rows, cols = cfg["shape"][-2:]
            self.assertEqual(rows % 32, 0)
            for width in amax_tile.WIDTHS.values():
                self.assertEqual(cols % width, 0)
                self.assertEqual(width * 2 % 32, 0)
            self.assertEqual(len(amax_tile.variants(case)), 2)

    def test_cpu_emulation(self):
        class Matrix:
            def __init__(self, x):
                self.x = x

            def __getitem__(self, indices):
                if isinstance(indices, int):
                    return self.x[indices:indices + 16]
                row, col = indices
                return self.x[row:row + 16, col:col + width]

        def emulate(body):
            def run(x):
                nonlocal lane
                out = torch.full_like(expected, torch.nan)
                for lane in range(expected.numel() // 16):
                    body(Matrix(x), Matrix(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(count * 32, expected.numel())
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual(count, dst.numel())
            self.assertEqual(mode, "CAST_NONE" if dst.dtype == torch.float32 else "CAST_RINT")
            dst.copy_(src)

        def reduce(src, dst, dim):
            self.assertEqual(src.dtype, torch.float32)
            dst.copy_(src.amax(dim))

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            reduce_max=reduce, tile=SimpleNamespace(cast=cast, max=lambda dst, a, b: torch.maximum(a, b, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case in amax_tile.CASES:
                for seed in (75, 193):
                    (x,), expected = amax.inputs(case, seed)
                    for variant, width in amax_tile.WIDTHS.items():
                        with self.subTest(case=case, seed=seed, variant=variant):
                            fn = amax_tile.build(case, variant)
                            amax_tile.check(fn(x), expected)

            # 全负行、跨平面首尾和不同列的最大值，检测错误初始化、漏片和行串扰。
            case = "3d-multidim-float16"
            x = torch.full((4, 128, 4096), -10.0, dtype=torch.float16)
            x[0, 0, 0], x[-1, -1, -1], x[2, 42, 1024] = -1, -2, -3
            expected = x.amax((0, 2))
            for variant, width in amax_tile.WIDTHS.items():
                amax_tile.check(amax_tile.build(case, variant)(x), expected)


if __name__ == "__main__":
    unittest.main()

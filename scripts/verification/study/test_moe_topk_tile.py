"""用 CPU 模拟分块索引与求和。编译和性能留给 910B2C。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import moe_topk, moe_topk_tile
else:
    import moe_topk
    import moe_topk_tile


class MoETileTest(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(set(moe_topk.CASES) - set(moe_topk_tile.CASES), {"ds-v3-grouped-t1-bfloat16"})
        self.assertIs(moe_topk_tile.inputs, moe_topk.inputs)
        self.assertIs(moe_topk_tile.check, moe_topk.check)
        for name, cfg in moe_topk_tile.CASES.items():
            self.assertEqual(cfg, dict(moe_topk.CASES[name], backend="hybrid"))
            for rows in moe_topk_tile.ROWS.values():
                self.assertEqual(cfg["shape"][0] % (2 * rows), 0)

    def test_cpu_tiles(self):
        class Matrix:
            def __init__(self, x):
                self.x = x

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    start, col = index
                    return self.x[start:start + rows, col:col + 8]
                return self.x[index:index + rows]

        def emulate(body):
            def run(x):
                nonlocal lane
                output = torch.full((len(x),), torch.nan)
                for lane in range(len(x) // rows):
                    body(Matrix(x), Matrix(output))
                torch.testing.assert_close(output, x.sum(-1), atol=0, rtol=0)
                return output
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(count * rows * 2, len(args[0]))
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            Tensor=lambda shape, kind: (shape, kind), prim_func=emulate, Kernel=kernel, copy=copy,
            Scope=lambda _: nullcontext(), barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            reduce_sum=lambda src, dst, dim: torch.sum(src, dim=dim, out=dst),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case in moe_topk_tile.CASES:
                for seed in (75, 193):
                    args, expected = moe_topk_tile.inputs(case, seed)
                    saved = tuple(x.clone() for x in args)
                    for variant, rows in moe_topk_tile.ROWS.items():
                        with self.subTest(case=case, seed=seed, variant=variant):
                            moe_topk_tile.check(moe_topk_tile.build(case, variant)(*args), expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(saved, args)))

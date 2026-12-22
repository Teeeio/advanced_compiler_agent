"""在 CPU 模拟 TileLang 分块和后续缩放，不代替 910B2C 编译与执行。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import rms, rms_tile
else:
    import rms
    import rms_tile


class TileRMSNormTest(unittest.TestCase):
    def test_workloads(self):
        self.assertIs(rms_tile.inputs, rms.inputs)
        self.assertIs(rms_tile.check, rms.check)
        self.assertEqual(len(rms_tile.CASES), 5)
        for case, cfg in rms_tile.CASES.items():
            self.assertEqual(cfg, dict(rms.CASES[case], backend="hybrid"))
            self.assertTrue(cfg["weight"])
            self.assertEqual(cfg["shape"][0] % 16, 0)
            for width in rms_tile.WIDTHS.values():
                self.assertEqual(cfg["shape"][1] % width, 0)

    def test_full_shapes(self):
        class GM:
            def __init__(self, tensor):
                self.x = tensor

            def __getitem__(self, idx):
                if isinstance(idx, int):
                    return self.x[idx:idx + 8]
                r, c = idx
                return self.x[r:r + 8, c:c + width]

        def emulate(body):
            def run(x):
                nonlocal lane
                out = torch.full((len(x),), torch.nan)
                for lane in range(len(x) // 8):
                    body(GM(x), GM(out))
                torch.testing.assert_close(out, x.float().square().sum(-1), rtol=1e-5, atol=1e-5)
                return out
            return run

        def kernel(count, is_npu):
            self.assertEqual(count * 16, len(expected))
            self.assertTrue(is_npu)
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual((dst.dtype, mode, count), (torch.float32, "CAST_NONE", src.numel()))
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            Tensor=lambda shape, kind: (shape, kind), prim_func=emulate, Kernel=kernel,
            Scope=lambda _: nullcontext(), alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            serial=range, barrier_all=lambda: None, copy=copy,
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst)),
            reduce_sum=lambda src, dst, dim: torch.sum(src, dim=dim, out=dst),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case in rms_tile.CASES:
                for seed in (75, 193):
                    args, expected = rms_tile.inputs(case, seed)
                    before = [x.clone() for x in args]
                    for variant, width in rms_tile.WIDTHS.items():
                        with self.subTest(case=case, seed=seed, variant=variant):
                            rms_tile.check(rms_tile.build(case, variant)(*args), expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))


if __name__ == "__main__":
    unittest.main()

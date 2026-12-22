"""以 CPU 模拟连续块、跨批次的 TileLang 内核读写和递推，保留两个 FP32 输出。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import state_passing, state_passing_native as native
else:
    import state_passing
    import state_passing_native as native


class StatePassingNativeTest(unittest.TestCase):
    def test_dsl(self):
        self.assertIs(native.inputs, state_passing.inputs)
        self.assertIs(native.check, state_passing.check)
        self.assertEqual(len(native.CASES), 6)

        class GM:
            def __init__(self, x, size):
                self.x, self.size = x, size

            def __getitem__(self, idx):
                row, col = idx
                return self.x[row:row + 1, col:col + self.size]

        def emulate(body):
            def run(x, d, init):
                nonlocal lane
                y = torch.full((b * (c + 1) * h, n), torch.nan)
                for lane in range(b * h * n // width):
                    body(GM(x, width), GM(d, c), GM(init, width), GM(y, width))
                return y
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(count * 2 * width, b * h * n)
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual((mode, count, dst.dtype), ("CAST_NONE", width, torch.float32))
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 sub=lambda dst, a, b: torch.sub(a, b, out=dst),
                                 exp=lambda dst, x: torch.exp(x, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in native.CASES.items():
                b, c, h, n = cfg["shape"]
                for seed in (75, 193):
                    args, expected = native.inputs(case, seed)
                    original = [x.clone() for x in args]
                    for variant in native.variants(case):
                        width = n // 2 if variant == "tl_state_half" else n
                        with self.subTest(case=case, seed=seed, variant=variant):
                            output = native.build(case, variant)(*args)
                            native.check(output, expected)
                            self.assertTrue(all(x.is_contiguous() for x in output))
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, original)))


if __name__ == "__main__":
    unittest.main()

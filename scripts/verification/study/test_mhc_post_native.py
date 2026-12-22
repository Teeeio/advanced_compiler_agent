"""CPU 模拟 MHCPost 的系数读取、两种行分块、融合运算和写回。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import mhc_post, mhc_post_native as native
else:
    import mhc_post
    import mhc_post_native as native


class MHCNativeTest(unittest.TestCase):
    def test_cpu_dsl(self):
        self.assertIs(native.inputs, mhc_post.inputs)
        self.assertIs(native.check, mhc_post.check)
        self.assertEqual(list(native.CASES), ["hidden-1920", "hidden-2560"])

        class GM:
            def __init__(self, x):
                self.x = x

            def __getitem__(self, idx):
                if isinstance(idx, int):
                    return self.x[idx:idx + 8]
                row, col = idx
                return self.x[row:row + 1, col:col + width]

        def emulate(body):
            def run(x, h, r):
                nonlocal lane
                out = torch.full_like(r, torch.nan)
                for lane in range(out.numel() // width):
                    body(GM(x), GM(h), GM(r), GM(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(count * 2 * width, expected.numel())
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual(mode, "CAST_NONE" if dst.dtype == torch.float32 else "CAST_RINT")
            self.assertEqual(count, src.numel())
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in native.CASES.items():
                for seed in (75, 193):
                    args, expected = native.inputs(case, seed)
                    original = [x.clone() for x in args]
                    for variant in native.variants(case):
                        width = cfg["shape"][-1] // (2 if variant == "tl_mhc_half" else 1)
                        with self.subTest(case=case, seed=seed, variant=variant):
                            native.check(native.build(case, variant)(*args), expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, original)))


if __name__ == "__main__":
    unittest.main()

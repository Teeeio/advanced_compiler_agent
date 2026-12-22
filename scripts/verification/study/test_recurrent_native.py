"""SSDRecurrent 两个内核的 CPU 执行检查。保留多头和多批次的跨步布局。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import recurrent, recurrent_native as native
else:
    import recurrent
    import recurrent_native as native


class RecurrentNativeTest(unittest.TestCase):
    def test_emulated_dsl(self):
        self.assertIs(native.inputs, recurrent.inputs)
        self.assertIs(native.check, recurrent.check)
        self.assertEqual(len(native.CASES), 4)

        class GM:
            def __init__(self, x):
                self.x = x

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    r, c = index
                    return self.x[r:, c:]
                return self.x[index:]

        def emulate(body):
            def run(*args):
                nonlocal lane
                shape, kind = body.__annotations__["Y"]
                out = torch.full(shape, torch.nan, dtype=getattr(torch, kind))
                for lane in range(b * h * p // width):
                    body(*map(GM, args), GM(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(2 * count * width, b * h * p)
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            region = tuple(slice(k) for k in map(min, src.shape, dst.shape))
            self.assertEqual(src[region].shape[-1] * src.element_size() % 32, 0)
            dst[region].copy_(src[region])

        def cast(dst, src, mode, count):
            self.assertEqual((mode, count, dst.dtype), ("CAST_NONE", src.numel(), torch.float32))
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 exp=lambda dst, x: torch.exp(x, out=dst)),
            reduce_sum=lambda src, dst, dim: torch.sum(src, dim=dim, out=dst),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in native.CASES.items():
                self.assertEqual(cfg, dict(recurrent.CASES[case], backend="tilelang"))
                b, h, p, n = 2, 4, *cfg["shape"][-2:]
                shape = [b, h, p, n]
                with patch.dict(cfg, shape=shape), patch.dict(recurrent.CASES[case], shape=shape):
                    for seed in (75, 193):
                        args, ref = native.inputs(case, seed)
                        before = [x.clone() for x in args]
                        for variant, width in native.GROUPS.items():
                            with self.subTest(case=case, seed=seed, variant=variant):
                                got = native.build(case, variant)(*args)
                                native.check(got, ref)
                                self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))


if __name__ == "__main__":
    unittest.main()

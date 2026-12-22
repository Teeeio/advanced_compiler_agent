"""验证一维 UB 系数索引和线性地址，覆盖块间步长以及跨批次的末态写回。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import state_passing, state_passing_fix as fixed
else:
    import state_passing
    import state_passing_fix as fixed


class FixedStatePassingTest(unittest.TestCase):
    def test_linear_dsl(self):
        self.assertIs(fixed.inputs, state_passing.inputs)
        self.assertIs(fixed.check, state_passing.check)
        self.assertEqual(len(fixed.CASES), 6)

        class GM:
            def __init__(self, value, size):
                self.value = value
                self.size = size

            def __getitem__(self, start):
                return self.value[start:start + self.size]

        def emulate(body):
            def run(x, d, init):
                nonlocal lane
                out = torch.full((b * (c + 1) * h * n,), torch.nan)
                for lane in range(b * h * n // width):
                    body(GM(x, width), GM(d, c), GM(init, width), GM(out, width))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(2 * count * width, b * h * n)
            return nullcontext(divmod(lane, 2))

        def alloc(shape, kind):
            # 0.1.4 的二维 UB 标量 scale[0,i] 在原方案中重复取首项。
            self.assertEqual(len(shape), 1)
            return torch.empty(shape, dtype=getattr(torch, kind))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=alloc,
            tile=SimpleNamespace(cast=lambda dst, src, mode, count: dst.copy_(src),
                                 mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 sub=lambda dst, a, b: torch.sub(a, b, out=dst),
                                 exp=lambda dst, x: torch.exp(x, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in fixed.CASES.items():
                self.assertEqual(cfg, dict(state_passing.CASES[case], backend="tilelang"))
                b, c, h, n = cfg["shape"]
                for seed in (75, 193):
                    args, expected = fixed.inputs(case, seed)
                    for variant in fixed.variants(case):
                        width = int(variant.rsplit("_", 1)[1])
                        with self.subTest(case=case, seed=seed, variant=variant):
                            fn = fixed.build(case, variant)
                            outputs = fn(*args)
                            fixed.check(outputs, expected)
                            self.assertTrue(all(t.is_contiguous() for t in outputs))
                            if case == "1p3b-init-fp16" and seed == 75:
                                # 复现定位：零增量、单位初态，每块状态直接给出各次衰减的累计乘积。
                                x, d, init = args
                                states, last = fn(torch.zeros_like(x), d, torch.ones_like(init))
                                factors = d.exp().cumprod(-1)
                                torch.testing.assert_close(states[:, 1:, :, 0], factors[:, :, :-1].transpose(1, 2))
                                torch.testing.assert_close(last[:, :, 0], factors[:, :, -1])


if __name__ == "__main__":
    unittest.main()

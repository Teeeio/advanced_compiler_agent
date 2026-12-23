"""CPU 执行两遍分块索引与 FP32 归约。不能验证真实 DSL 编译和设备同步。"""
from contextlib import nullcontext
from math import prod
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import rms, rms_native, rms_transfer, rms_writeback
else:
    import rms
    import rms_native
    import rms_transfer
    import rms_writeback


class NativeRMSTest(unittest.TestCase):
    def test_scope(self):
        self.assertIs(rms_native.inputs, rms.inputs)
        self.assertIs(rms_native.check, rms.check)
        self.assertEqual(len(rms_native.CASES), 16)
        for case, cfg in rms_native.CASES.items():
            self.assertEqual(cfg, dict(rms.CASES[case], backend="tilelang"))
            self.assertTrue(cfg["weight"])
            self.assertEqual(prod(cfg["shape"][:-1]) % 16, 0)
            self.assertEqual(len(rms_native.variants(case)), 2)
            for variant in rms_native.variants(case):
                width = int(variant.split("_")[-1])
                self.assertEqual(width % 16, 0)
                self.assertEqual(cfg["shape"][-1] % width, 0)

    def test_cpu_dsl(self):
        class GM:
            def __init__(self, value):
                self.value = value

            def __getitem__(self, rc):
                r, c = rc
                return self.value[r:, c:]

        def emulate(body):
            def run(x, w):
                nonlocal lane
                out = torch.full_like(x, torch.nan)
                for lane in range(len(x) // 8):
                    body(GM(x), GM(w), GM(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertEqual(count * 16, prod(shape[:-1]))
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            rows, cols = map(min, src.shape, dst.shape)
            dst[:rows, :cols].copy_(src[:rows, :cols])

        def cast(dst, src, mode, count):
            self.assertEqual(mode, "CAST_NONE" if dst.dtype == torch.float32 else "CAST_RINT")
            self.assertEqual(count, src.numel())
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 rsqrt=lambda dst, x: torch.rsqrt(x, out=dst)),
            reduce_sum=lambda src, dst, dim: torch.sum(src, dim=dim, out=dst),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in rms_native.CASES.items():
                # CPU 模拟保留每种原始宽度和 3D 头布局，二维用例取两个双核组。
                shape = cfg["shape"] if len(cfg["shape"]) == 3 else [32, cfg["shape"][-1]]
                with patch.dict(cfg, shape=shape), patch.dict(rms.CASES[case], shape=shape):
                    for seed in (75, 193):
                        args, expected = rms_native.inputs(case, seed)
                        x, weight = args
                        # 近零行显式核查两个不同 epsilon 和归一化次序。
                        row = x.view(-1, shape[-1])[0]
                        row.fill_(1e-4)
                        expected.view(-1, shape[-1])[0] = torch.nn.functional.rms_norm(
                            row.float(), (shape[-1],), weight.float(), cfg["eps"])
                        before = x.clone(), weight.clone()
                        tests = [(rms_native, v) for v in rms_native.variants(case)]
                        if case in rms_writeback.CASES or case in rms_transfer.CASES:
                            tests.append((rms_writeback, "tl_rms_512_store4096"))
                        for mod, variant in tests:
                            with self.subTest(case=case, seed=seed, variant=variant):
                                mod.check(mod.build(case, variant)(*args), expected)
                                self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, before)))


if __name__ == "__main__":
    unittest.main()

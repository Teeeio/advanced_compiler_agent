"""在 CPU 模拟 SSD 分块、两次输出布局和 FP32 逐步累加，不替代 NPU 编译验证。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import ssd, ssd_native as native
else:
    import ssd
    import ssd_native as native


class SSDNativeTest(unittest.TestCase):
    def test_full_fp32_recurrence(self):
        self.assertIs(native.inputs, ssd.inputs)
        self.assertIs(native.check, ssd.check)
        self.assertEqual(len(native.CASES), 5)
        for case, cfg in native.CASES.items():
            self.assertEqual(cfg, dict(ssd.CASES[case], backend="tilelang"))
            b, s, h = cfg["shape"]
            q = cfg["chunk_len"]
            self.assertEqual((s % q, h % 16), (0, 0))
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed):
                    args, expected = native.inputs(case, seed)
                    x = args[0] + args[2] if cfg["bias"] else args[0]
                    step = x.clamp_min(0) + ((-x.abs()).exp() + 1).log()
                    dt = step.view(b, s // q, q, h).permute(0, 3, 1, 2).contiguous()
                    sums = dt * args[1].view(1, h, 1, 1)
                    for i in range(1, q):
                        sums[..., i] += sums[..., i - 1]
                    native.check((dt.to(expected[0].dtype), sums), expected)

    def test_emulated_dsl(self):
        class GM:
            def __init__(self, x):
                self.x = x

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    r, c = index
                    return self.x[r:r + 16, c:c + 16]
                return self.x[index:index + width]

        def emulate(body):
            def run(*args):
                nonlocal lane
                shape, kind = body.__annotations__["Y"]
                out = torch.full(shape, torch.nan, dtype=getattr(torch, kind))
                lanes = b * s * h // (q * width if len(shape) == 1 else 256)
                for lane in range(lanes):
                    body(*map(GM, args), GM(out))
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertLess(lane, count * 2)
            return nullcontext(divmod(lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual((mode, count, src.dtype), ("CAST_RINT", 256, torch.float32))
            dst.copy_(src)

        lane = 0
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 sub=lambda dst, a, b: torch.sub(a, b, out=dst),
                                 max=lambda dst, a, b: torch.maximum(a, b, out=dst),
                                 abs=lambda dst, a: torch.abs(a, out=dst),
                                 exp=lambda dst, a: torch.exp(a, out=dst),
                                 ln=lambda dst, a: torch.log(a, out=dst),
                                 transpose=lambda dst, a: dst.copy_(a.T)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in native.CASES.items():
                b, s, h = 2, 512, cfg["shape"][-1]
                q = cfg["chunk_len"]
                shape = [b, s, h]
                with patch.dict(cfg, shape=shape), patch.dict(ssd.CASES[case], shape=shape):
                    for seed in (75, 193):
                        args, ref = native.inputs(case, seed)
                        if seed == 193:
                            # 测正负极值和相邻块前缀重置。
                            args[0][0, q - 1].fill_(100)
                            args[0][0, q].fill_(-100)
                            ref = ssd.build(case, "torch_scan_then_permute")(*args)
                        saved = [x.clone() for x in args]
                        for variant in native.variants(case):
                            width = 16 if variant == "tl_scan_16" else h
                            with self.subTest(case=case, seed=seed, variant=variant):
                                got = native.build(case, variant)(*args)
                                native.check(got, ref)
                                self.assertTrue(all(t.is_contiguous() for t in got))
                                self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))


if __name__ == "__main__":
    unittest.main()

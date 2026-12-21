"""CPU-only checks of the BF16 Add layout, DSL operation order and rounding."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import add_cast
else:
    import add_cast


class PromotedAddTest(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(add_cast.OP, "AddFwdOp")
        self.assertEqual(list(add_cast.CASES), [
            "hidden-state-prefill-bf16", "llama-7b-ffn-bf16", "linear-bias-bf16",
        ])
        for case in add_cast.CASES:
            self.assertEqual(list(add_cast.variants(case)), [
                "tl_fp32_2048", "tl_fp32_4096", "tl_fp32_1024",
            ])
        with self.assertRaises(KeyError):
            add_cast.build("linear-bias-bf16", "tl_ub2048")

    def test_cpu_emulation(self):
        import torch

        class Matrix:
            def __init__(self, tensor):
                self.tensor = tensor

            def __getitem__(self, index):
                r, j = index
                return self.tensor[r:r + 1, j:j + width]

        def emulate(body):
            def run(a, b):
                nonlocal lane
                out = torch.empty_like(a)
                buffers = Matrix(a), Matrix(b), Matrix(out)
                self.assertEqual(a.numel() % (width * 2), 0)
                for lane in range(a.numel() // width):
                    trace.clear()
                    body(*buffers)
                    self.assertEqual(trace, [
                        "bfloat16", "bfloat16", "bfloat16", "float32", "float32", "float32",
                        "copy", "copy", "|", "CAST_NONE", "CAST_NONE", "|", "add", "|",
                        "CAST_RINT", "|", "copy",
                    ])
                return out
            return run

        def kernel(count, is_npu):
            self.assertEqual(count * 2 * width, expected.numel())
            self.assertTrue(is_npu)
            return nullcontext(divmod(lane, 2))

        def alloc(shape, kind):
            self.assertEqual(shape, (1, width))
            trace.append(kind)
            return torch.empty(shape, dtype=getattr(torch, kind))

        def copy(src, dst):
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.dtype, dst.dtype)
            trace.append("copy")
            dst.copy_(src)

        def cast(dst, src, mode, count):
            self.assertEqual(count, width)
            self.assertEqual((src.dtype, dst.dtype), (torch.bfloat16, torch.float32)
                             if mode == "CAST_NONE" else (torch.float32, torch.bfloat16))
            trace.append(mode)
            dst.copy_(src)

        def add(dst, x, y):
            self.assertEqual((dst.dtype, x.dtype, y.dtype), (torch.float32,) * 3)
            trace.append("add")
            torch.add(x, y, out=dst)

        lane, trace = 0, []
        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), alloc_ub=alloc, copy=copy,
            barrier_all=lambda: trace.append("|"), tile=SimpleNamespace(cast=cast, add=add),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case in add_cast.CASES:
                args, expected = add_cast.inputs(case, 75)
                for variant in add_cast.variants(case):
                    with self.subTest(case=case, variant=variant):
                        width = int(variant.split("_")[-1])
                        add_cast.check(add_cast.build(case, variant)(*args), expected)

            # A halfway case with an even trailing bit rounds down, an odd one up.
            args, expected = add_cast.inputs("linear-bias-bf16", 193)
            args[0][0, :2] = torch.tensor([1.0, 1.0 + 2**-7])
            args[1][0, :2] = 2**-8
            expected[0, :2] = torch.tensor([1.0, 1.0 + 2**-6])
            width = 2048
            result = add_cast.build("linear-bias-bf16", "tl_fp32_2048")(*args)
            self.assertTrue(torch.equal(result[0, :2], expected[0, :2]))
            with self.assertRaises(AssertionError):
                add_cast.check(result.float(), expected)


if __name__ == "__main__":
    unittest.main()

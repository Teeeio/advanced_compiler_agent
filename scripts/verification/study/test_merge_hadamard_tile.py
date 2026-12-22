"""在 CPU 执行混合版的框架路径与分块索引。DSL 编译和同步仍需 NPU 验证。"""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import hadamard, hadamard_tile, merge, merge_tile
else:
    import hadamard
    import hadamard_tile
    import merge
    import merge_tile


class MergeHadamardTileTest(unittest.TestCase):
    def setUp(self):
        class GM:
            def __init__(self, value):
                self.value = value

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    r, c = index
                    return self.value[r:, c:]
                return self.value[index:]

        def emulate(body):
            def run(*args):
                shape, kind = body.__annotations__["C"]
                out = torch.full(shape, torch.nan, dtype=getattr(torch, kind))
                self.lane, self.count = 0, 1
                while self.lane < self.count:
                    body(*map(GM, args), GM(out))
                    self.lane += 1
                return out
            return run

        def kernel(count, is_npu):
            self.assertTrue(is_npu)
            self.assertGreater(count, 0)
            self.count = count * 2
            return nullcontext(divmod(self.lane, 2))

        def copy(src, dst):
            self.assertEqual(src.dtype, dst.dtype)
            self.assertEqual(src.data_ptr() % 32, 0)
            self.assertEqual(dst.data_ptr() % 32, 0)
            region = tuple(slice(n) for n in map(min, src.shape, dst.shape))
            self.assertEqual(src[region].shape[-1] * src.element_size() % 32, 0)
            dst[region].copy_(src[region])

        def cast(dst, src, mode, count):
            self.assertEqual(mode, "CAST_NONE" if dst.dtype == torch.float32 else "CAST_RINT")
            self.assertEqual(count, src.numel())
            dst.copy_(src)

        language = SimpleNamespace(
            prim_func=emulate, Tensor=lambda shape, kind: (shape, kind), Kernel=kernel,
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            tile=SimpleNamespace(cast=cast, mul=lambda dst, a, b: torch.mul(a, b, out=dst),
                                 add=lambda dst, a, b: torch.add(a, b, out=dst),
                                 sub=lambda dst, a, b: torch.sub(a, b, out=dst)),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        modules = patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language})
        modules.start()
        self.addCleanup(modules.stop)

    def test_scope_and_cpu(self):
        for original, candidate in ((merge, merge_tile), (hadamard, hadamard_tile)):
            self.assertEqual(candidate.OP, original.OP)
            self.assertIs(candidate.inputs, original.inputs)
            self.assertIs(candidate.check, original.check)
            self.assertEqual(candidate.CASES, {k: dict(v, backend="hybrid") for k, v in original.CASES.items()})
            for case, cfg in candidate.CASES.items():
                # 保留实际宽度、头数及基矩阵。仅减少 CPU 模拟的行数。
                shape = [2 if original is merge else 32, *cfg["shape"][1:]]
                with patch.dict(cfg, shape=shape), patch.dict(original.CASES[case], shape=shape):
                    for seed in (75, 193):
                        args, expected = candidate.inputs(case, seed)
                        before = [x.clone() for x in args]
                        for variant in candidate.variants(case):
                            with self.subTest(case=case, seed=seed, variant=variant):
                                candidate.check(candidate.build(case, variant)(*args), expected)
                                self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, before)))

    def test_invalid_attention_states(self):
        case = "qwen3-235b-dcp-bfloat16"
        shape = [1, 64, 128]
        with patch.dict(merge_tile.CASES[case], shape=shape), patch.dict(merge.CASES[case], shape=shape):
            (va, sa, vb, sb), _ = merge_tile.inputs(case, 75)
            va[0, :2], sa[0, :2] = torch.nan, -torch.inf
            vb[0, 1:3], sb[0, 1:3] = torch.nan, -torch.inf
            v, s = merge_tile.build(case, "tl_weighted_sum")(va, sa, vb, sb)
            self.assertTrue(torch.equal(v[0, 0], vb[0, 0]))
            self.assertTrue(torch.equal(v[0, 2], va[0, 2]))
            self.assertEqual(torch.count_nonzero(v[0, 1]), 0)
            self.assertEqual(s[0, 1], -torch.inf)


if __name__ == "__main__":
    unittest.main()

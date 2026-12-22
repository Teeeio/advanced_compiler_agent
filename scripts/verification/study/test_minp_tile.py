"""CPU replay of the segment indexing and complete MinP logit mask."""
import sys
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import minp, minp_tile as study
else:
    import minp
    import minp_tile as study


class MinPTile(unittest.TestCase):
    def test_layout(self):
        self.assertIs(study.check, minp.check)
        self.assertIs(study.inputs, minp.inputs)
        self.assertEqual(study.CASES, {k: dict(v, backend="hybrid") for k, v in minp.CASES.items()})
        for cfg in study.CASES.values():
            rows, vocab = cfg["shape"]
            m, n, width = study.layout(rows, vocab)
            self.assertEqual(m * n, rows * vocab)
            self.assertEqual((m % 32, n % width, width * 4 % 32), (0, 0, 0))

    def test_emulate(self):
        def copy(src, dst):
            if src.ndim == 0:
                src = src.as_strided(dst.shape, (cols, 1))
            else:
                dst = dst.as_strided(src.shape, (1,))
            dst.copy_(src)

        def emulate(body):
            def run(x):
                nonlocal lane, cols
                m, cols = x.shape
                out = torch.full((m,), torch.nan)
                for lane in range(m // 16):
                    body(x, out)
                return out
            return run

        lane = cols = 0
        dsl = SimpleNamespace(
            prim_func=emulate, Tensor=lambda *a: None,
            Kernel=lambda count, is_npu: nullcontext(divmod(lane, 2)),
            Scope=lambda _: nullcontext(), serial=range, copy=copy, barrier_all=lambda: None,
            alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)),
            reduce_max=lambda src, dst, dim: dst.copy_(src.amax(dim)),
            tile=SimpleNamespace(max=lambda dst, a, b: torch.maximum(a, b, out=dst)))
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=dsl)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": dsl}):
            for case in study.CASES:
                candidate = study.build(case, "tl_max_masked_fill")
                for seed in (75, 193):
                    args, expected = study.inputs(case, seed)
                    study.check(candidate(*args), expected)
            name = "llama-8b-b1-float32"
            x = torch.full(study.CASES[name]["shape"], -5.)
            x[0, 0] = x[0, -1] = -2.
            p = torch.ones(1)
            expected = minp.build(name, "torch_masked_fill")(x, p)
            study.check(study.build(name, "tl_max_masked_fill")(x, p), expected)


if __name__ == "__main__":
    unittest.main()

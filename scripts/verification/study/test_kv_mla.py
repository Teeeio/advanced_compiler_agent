"""Exercise TileLang copy offsets on CPU, including a skipped slot and RoPE."""
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import kv_mla as study
else:
    import kv_mla as study


class MLAWrite(unittest.TestCase):
    def test_full_sizes(self):
        def copy(src, dst):
            width = max(src.numel(), dst.numel())
            dst.as_strided((width,), (1,)).copy_(src.as_strided((width,), (1,)))

        def emulate(body):
            def run(a, b):
                nonlocal lane
                result = a.new_full((len(a), 576), torch.nan)
                for lane in range(len(a)):
                    body(a, b, result)
                return result
            return run

        lane = 0
        dsl = SimpleNamespace(prim_func=emulate, Kernel=lambda m, is_npu: nullcontext(divmod(lane, 2)),
                              Scope=lambda s: nullcontext(), Tensor=lambda *a: None, barrier_all=lambda: None,
                              alloc_ub=lambda shape, kind: torch.empty(shape, dtype=getattr(torch, kind)), copy=copy)
        tl = SimpleNamespace(jit=lambda out_idx: lambda f: f, language=dsl)
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": dsl}):
            for case, cfg in study.CASES.items():
                self.assertEqual(cfg["shape"][0] % 2, 0)
                for seed in (75, 193):
                    args, ref = study.inputs(case, seed)
                    before = args[2].clone()
                    for variant in study.variants(case):
                        study.check(study.build(case, variant)(*args), ref)
                        study.check(args[2], before)

    def test_skip_and_boundaries(self):
        case = next(iter(study.CASES))
        x = torch.randn(3, 576).bfloat16()
        cache = torch.zeros(2, 2, 576, dtype=x.dtype)
        out = study.build(case, "torch_concat")(x[:, :512], x[:, 512:], cache, torch.tensor([3, -1, 0]))
        self.assertTrue(torch.equal(out.view(4, 576)[[3, 0]], x[[0, 2]]))
        self.assertFalse(out.view(4, 576)[1:3].any())
        self.assertFalse(cache.any())


if __name__ == "__main__":
    unittest.main()

"""Exercise the actual lane loop with CPU tensors. No NPU compilation implied."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import topp_tile as study
else:
    import topp_tile as study


def emulate(rows, width):
    import torch

    def copy(src, dst):
        # T.copy uses a scalar GM address and the other buffer's extent.
        size = max(src.numel(), dst.numel())
        dst.as_strided((size,), (1,)).copy_(src.as_strided((size,), (1,)))

    dsl = SimpleNamespace(Tensor=lambda *a: None, prim_func=lambda f: f,
                          Scope=lambda scope: nullcontext(), serial=range,
                          alloc_ub=lambda shape, kind: torch.empty(shape),
                          copy=copy, barrier_all=lambda: None, pipe_barrier=lambda pipe: None,
                          tile=SimpleNamespace(add=lambda dst, x, y: torch.add(x, y, out=dst)))
    tl = SimpleNamespace(language=dsl, jit=lambda **kw: lambda f: f)
    with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": dsl}):
        main = study._compile(rows, width)

    def run(x):
        out = torch.full((rows, 16), torch.nan)
        for pid in range(rows):
            for vid in range(2):
                dsl.Kernel = lambda m, is_npu: nullcontext((pid, vid))
                main(x, out)
        return out

    return run


class LaneSum(unittest.TestCase):
    def test_contract(self):
        self.assertIs(study.inputs, study.stable.inputs)
        self.assertIs(study.check, study.stable.check)
        self.assertEqual(len(study.CASES), 9)
        for name, cfg in study.CASES.items():
            self.assertEqual(cfg, dict(study.stable.CASES[name], backend="hybrid"))
            self.assertEqual(cfg["shape"][1] % 128, 0)
            self.assertEqual(list(study.variants(name)), ["torch_lane_gather", "tl_lane_gather"])

    def test_exact_order_and_width(self):
        import torch

        for rows, n in [(1, 128), (3, 384), (1, 201088)]:
            x = torch.rand((rows, n), generator=torch.Generator().manual_seed(75))
            x[:, 0] += 2**24  # Reordering this lane changes the result.
            blocks = x.view(rows, -1, 16)
            expected = blocks[:, 0].clone()
            for i in range(1, blocks.shape[1]):
                expected.add_(blocks[:, i])
            self.assertTrue(torch.equal(emulate(rows, n)(x), expected))

    def test_gather_pipeline(self):
        import torch

        case = "llama-8b-b1-fp32"
        with patch.object(torch.backends.cpu, "get_cpu_capability", return_value="AVX512"), \
                patch.object(study.stable, "sys", SimpleNamespace(platform="linux")), \
                patch.object(study, "_compile", return_value=emulate(*study.CASES[case]["shape"])):
            base, candidate = [study.build(case, v) for v in study.variants(case)]
            for seed in (75, 193):
                args, _ = study.inputs(case, seed)
                study.check(candidate(*args), base(*args))


if __name__ == "__main__":
    unittest.main()

"""离线核对性能用例名、原始规格、框架实现与概率边界。"""
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import minp, topp
else:
    import minp, topp

ROOT = Path(__file__).resolve().parents[3]


class SamplingCases(unittest.TestCase):
    def test_delivery_ids(self):
        with (ROOT / "operators/MinPMaskFwdOp/perf/summary.csv").open(encoding="utf-8") as f:
            self.assertEqual(list(minp.CASES), [r["case"] for r in csv.DictReader(f)])
        path = ROOT / "operators/TopPMaskFwdOp/perf/per_case.json"
        rows = json.loads(path.read_text("utf-8"))["cases"]
        self.assertEqual(list(topp.CASES), [r["case"] for r in rows])
        for module, count in ((minp, 8), (topp, 9)):
            self.assertEqual(len(module.CASES), count)
            self.assertEqual(json.loads(json.dumps(module.CASES)), module.CASES)
            names = {tuple(module.variants(case)) for case in module.CASES}
            self.assertEqual(len(names), 1)
            self.assertEqual(len(next(iter(names))), 2)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "需要 PyYAML 读取 manifest")
    def test_manifest(self):
        import yaml

        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/sampling.yaml"
        manifest = yaml.safe_load(spec.read_text("utf-8"))
        aliases = {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16"}
        for module in (minp, topp):
            expected = {}
            for row in manifest[module.OP]["workloads"]:
                for item in row["dtype_cases"]:
                    dtype = item["T"]
                    suffix = aliases[dtype] if module is topp else dtype
                    expected[f"{row['label']}-{suffix}"] = {
                        "shape": [row["B"], row["V"]], "dtype": dtype, "backend": "torch"
                    }
            self.assertEqual(module.CASES, expected)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU 精度测试需要 torch")
class SamplingCPU(unittest.TestCase):
    def compare(self, module, logits, p, expected):
        import torch

        case = next(iter(module.CASES))
        original = logits.clone(), p.clone()
        for name in module.variants(case):
            out = module.build(case, name)(logits, p)
            module.check(out, expected)
            module.check(logits, original[0])
            self.assertTrue(torch.equal(p, original[1]))

    def test_seeded_workloads(self):
        import torch

        for module in (minp, topp):
            for dtype in ("float16", "bfloat16", "float32"):
                cfg = {"shape": [17, 259], "dtype": dtype}
                with patch.dict(module.CASES, {"small": cfg}):
                    (x, p), ref = module.inputs("small", 75)
                    rng = torch.Generator().manual_seed(75)
                    logits = torch.randn(17, 259, generator=rng).to(getattr(torch, dtype))
                    torch.randn(17, generator=rng)
                    u = torch.rand(17, generator=rng)
                    self.assertTrue(torch.equal(x, logits))
                    self.assertEqual(p.dtype, torch.float32)
                    self.assertEqual(p[0].item(), 1.0)
                    if module is minp:
                        self.assertEqual(p[1].item(), 0.0)
                        self.assertTrue(torch.equal(p[2:], u[2:] * 0.2 + 0.05))
                    else:
                        self.assertTrue(torch.equal(p[1:], u[1:] * 0.45 + 0.5))
                    self.compare(module, x, p, ref)

    def test_minp_threshold_and_endpoints(self):
        import torch

        inf = torch.inf
        cutoff = torch.tensor(0.5).log().item()
        x = torch.tensor([[3., 3., 2.], [-0., 0., -5.], [0., cutoff, -1.], [torch.nan, 1., 2.]])
        p = torch.tensor([1., 0., 0.5, 0.8])
        expected = x.clone()
        expected[0, 2] = expected[2, 2] = -inf
        self.compare(minp, x, p, expected)

    def test_topp_ties_underflow_and_nonfinite(self):
        import torch

        # 前两行概率均为 [0.5, 0.25, 0.25]。刚超过 0.5 时，两个并列项都要保留。
        peak = torch.tensor(2.).log().item()
        x = torch.tensor([[peak, 0., 0.], [peak, 0., 0.], [1., 2., 3.],
                          [0., -1000., -torch.inf], [torch.inf, 2., -1.], [1., 1., 1.]])
        p = torch.tensor([0.5, 0.5001, 0., 1., 0.1, 0.1])
        expected = x.clone()
        expected[0, 1:] = expected[2, :] = expected[3, 1] = -torch.inf
        topp.check(topp.reference(x, p), expected)
        self.compare(topp, x, p, expected)

    def test_reject_dtype_shape_mask_and_bit_changes(self):
        import torch

        expected = torch.tensor([[-0., 1.]])
        for module in (minp, topp):
            for bad in (expected.half(), expected.flatten(), expected.abs(), torch.tensor([[-0., -torch.inf]])):
                with self.assertRaises(AssertionError):
                    module.check(bad, expected)


if __name__ == "__main__":
    unittest.main()

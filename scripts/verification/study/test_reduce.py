"""CPU-only checks. The fused RMSNorm call is replaced by a local test double."""

import json
import sys
import unittest
from math import prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import amax, rms
else:
    import amax
    import rms


class ReductionTest(unittest.TestCase):
    def test_original_workloads(self):
        import yaml

        root = Path(__file__).resolve().parents[3]
        specs = root / "TileOPs-ascend950/src/tileops/manifest/spec"
        for module, spec in ((amax, "reduction.yaml"), (rms, "norm.yaml")):
            delivered = root / "operators" / module.OP / "perf/per_case.json"
            records = json.loads(delivered.read_text(encoding="utf-8"))["cases"]
            self.assertEqual(list(module.CASES), [row["case"] for row in records])
            self.assertEqual(json.loads(json.dumps(module.CASES)), module.CASES)
            rows = yaml.safe_load((specs / spec).read_text(encoding="utf-8"))[module.OP]
            for row in rows["workloads"]:
                for dtype in row["dtype_cases"]:
                    case = f"{row['label']}-{dtype['T']}"
                    cfg = module.CASES[case]
                    self.assertEqual(cfg["dtype"], dtype["T"])
                    self.assertEqual(cfg["backend"], "torch")
                    self.assertEqual(len(module.variants(case)), 2)
                    if module is amax:
                        self.assertEqual((cfg["shape"], cfg["dim"]), (row["S"], row["dim"]))
                    else:
                        self.assertEqual(cfg["shape"], row["B"] + row["normalized_shape"])
                        self.assertEqual(cfg["weight"], "weight" in row.get("some", []))
                        self.assertEqual(cfg["eps"], row.get("eps", 2.0 ** -23))
                        self.assertEqual(cfg["large"], prod(cfg["shape"]) == 2**31)
        self.assertEqual(sum(meta["large"] for meta in rms.CASES.values()), 6)

    def test_amax_full_shapes(self):
        for case in amax.CASES:
            with self.subTest(case=case):
                args, expected = amax.inputs(case, 75)
                for variant in amax.variants(case):
                    amax.check(amax.build(case, variant)(*args), expected)
        with self.assertRaises(AssertionError):
            amax.check(expected + 1, expected)

    def test_rms_original_widths_and_chunking(self):
        import torch

        def fused(x, weight, epsilon):
            calls.append(epsilon)
            if not cfg["weight"]:
                self.assertTrue(torch.equal(weight, torch.ones_like(weight)))
            y = x.float() / (x.float().square().mean(-1, keepdim=True) + epsilon).sqrt()
            return (y * weight.float()).to(x.dtype), None

        with patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_rms_norm=fused)}):
            for case, cfg in rms.CASES.items():
                # Keep original widths and all ranks. Limit large CPU fixtures to four rows.
                shape = cfg["shape"]
                if prod(shape) > 2**22:
                    shape = [4, shape[-1]]
                with self.subTest(case=case), patch.dict(cfg, shape=shape):
                    args, expected = rms.inputs(case, 193)
                    self.assertEqual(len(args), 1 + cfg["weight"])
                    original = [a.clone() for a in args]
                    calls = []
                    for variant in rms.variants(case):
                        rms.check(rms.build(case, variant)(*args), expected)
                    self.assertEqual(calls, [cfg["eps"]] * cfg["chunks"])
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, original)))
        for wrong in (expected.float(), expected.flatten(), expected + 1, expected * float("nan")):
            with self.assertRaises(AssertionError):
                rms.check(wrong, expected)


if __name__ == "__main__":
    unittest.main()

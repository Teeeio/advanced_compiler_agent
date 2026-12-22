"""Check the historical Conv2d contract and both timed layouts on CPU."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import conv2d
else:
    import conv2d


class Conv2dTest(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        manifest = root / "TileOPs-ascend950/src/tileops/manifest/spec/convolution.yaml"
        rows = yaml.safe_load(manifest.read_text("utf8"))[conv2d.OP]["workloads"]
        data = root / "scripts/verification/ledger/data/extra-cases.json"
        ledger = json.loads(data.read_text("utf8"))[conv2d.OP]["cases"]
        self.assertEqual(len(conv2d.CASES), 31)
        self.assertEqual(list(conv2d.CASES), [row["name"] for row in ledger])
        with (root / "operators" / conv2d.OP / "perf/summary.csv").open(encoding="utf8") as fd:
            self.assertEqual(list(conv2d.CASES), [row["case"] for row in csv.DictReader(fd)])
        expected = {}
        for row in rows:
            groups = row.get("groups", 1)
            for dtype in row["dtype_cases"]:
                key = f"{row['label']}-{dtype['T']}"
                expected[key] = (row, dtype["T"], groups)
        self.assertEqual(list(conv2d.CASES), list(expected))
        for key, cfg in conv2d.CASES.items():
            row, dtype, groups = expected[key]
            self.assertEqual(cfg["shape"], [row["N"], row["C_in"], row["H"], row["W"]])
            self.assertEqual(cfg["other_shape"], [row["C_out"], row["C_in"] // groups, row["kH"], row["kW"]])
            self.assertEqual(cfg["dtype"], dtype)
            self.assertEqual(cfg["bias"], "bias" in row.get("some", []))
            self.assertEqual(cfg["groups"], groups)
            for param in ("stride", "padding", "dilation"):
                self.assertEqual([cfg[param]] * 2, row.get(param, [1, 1]))

    def test_seeds_and_bias(self):
        key = "stem-bias-float16"
        for seed, name in ((75, key), (193, key + ":193")):
            (x, weight, bias), ref = conv2d.inputs(key, seed)
            g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little"))
            self.assertTrue(torch.equal(x, torch.randn(x.shape, dtype=torch.float16, generator=g)))
            self.assertTrue(torch.equal(weight, torch.randn(weight.shape, dtype=torch.float16, generator=g)))
            self.assertTrue(torch.equal(bias, torch.zeros(64, dtype=torch.float16)))
            # Supplemental nonzero bias catches implementations skipping the optional input.
            bias.fill_(1)
            ref.copy_(torch.nn.functional.conv2d(x.float(), weight.float(), bias.float(), 2, 1))
            for variant in conv2d.variants(key):
                conv2d.check(conv2d.build(key, variant)(x, weight, bias), ref)

    def test_cpu(self):
        for key in ("stride2-bias-bfloat16", "mbv2-depthwise-float16", "resnext-grouped-3x3-float16",
                    "stage-down-5x5-float16", "classifier-1x1-bias-float16"):
            args, ref = conv2d.inputs(key, 193)
            for variant in conv2d.variants(key):
                with self.subTest(case=key, variant=variant):
                    conv2d.check(conv2d.build(key, variant)(*args), ref)

    def test_reject_bad_results(self):
        _, ref = conv2d.inputs("stem-float16", 75)
        with self.assertRaises(AssertionError):
            conv2d.check(ref.transpose(2, 3), ref)
        with self.assertRaises(AssertionError):
            conv2d.check(ref + 1, ref)
        ref.zero_()
        # Passes absolute tolerance but loses all relative energy.
        with self.assertRaisesRegex(AssertionError, "energy"):
            conv2d.check(ref + 1e-4, ref)


if __name__ == "__main__":
    unittest.main()

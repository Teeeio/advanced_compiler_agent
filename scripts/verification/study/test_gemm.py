import unittest
from pathlib import Path

import torch
import yaml
from study import gemm


class GemmTest(unittest.TestCase):
    def test_shapes_and_layouts(self):
        spec = Path(__file__).resolve().parents[3] / "TileOPs-ascend950/src/tileops/manifest/spec/gemm.yaml"
        workloads = yaml.safe_load(spec.read_text("utf-8"))[gemm.OP]["workloads"]
        names = set()
        for row in workloads:
            self.assertFalse(row["trans_a"])
            for t in row["dtype_cases"]:
                name = row["label"] + "-" + t["T"]
                names.add(name)
                cfg = gemm.CASES[name]
                self.assertEqual(cfg["shape"], [row["M"], row["K"]])
                self.assertEqual(cfg["dtype"], t["T"])
                self.assertEqual(cfg["trans_b"], row["trans_b"])
                dims = [row["N"], row["K"]]
                self.assertEqual(cfg["other_shape"], dims if row["trans_b"] else dims[::-1])
        self.assertEqual(names, gemm.CASES.keys())

    def test_both_layouts(self):
        for name in ("square-1k-float16", "square-1k-bfloat16", "ds-v3-m1-qkv-a-bfloat16"):
            args, ref = gemm.inputs(name, 75)
            for key in gemm.variants(name):
                gemm.check(gemm.build(name, key)(*args), ref)
            with self.assertRaises(AssertionError):
                gemm.check(ref + 100, ref)

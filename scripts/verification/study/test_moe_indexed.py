"""核对 IndexedExpertMLP 的规格、独立浮点输入、路由与门控顺序。"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_indexed as indexed
else:
    import moe_indexed as indexed


class IndexedExpertTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        item = yaml.safe_load(spec.read_text(encoding="utf-8"))[indexed.OP]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))["byOp"][indexed.OP]["cases"]
        self.assertEqual(list(indexed.CASES), [r["name"] for r in cases[6:]])
        self.assertEqual(item["signature"]["params"]["routed_scaling_factor"]["default"], 1.)
        self.assertTrue(item["signature"]["inputs"]["output"]["write_only"])
        row = item["workloads"][-1]
        self.assertNotIn("routed_scaling_factor", row)
        for dtype in row["dtype_cases"]:
            cfg = indexed.CASES[row["label"] + "-" + dtype["D"]]
            self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
            self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
            self.assertEqual(cfg["k"], row["K"])
            self.assertEqual(cfg["dtype"], dtype["D"])
            self.assertEqual(row["K"] * row["T"] // cfg["chunks"], 64)

    def test_reduced_width(self):
        for case, cfg in indexed.CASES.items():
            with self.subTest(case=case), patch.dict(cfg, shape=[128, 32, 32], other_shape=[32, 32]):
                for seed in (75, 193):
                    args, ref = indexed.inputs(case, seed)
                    x, gate_up, down, weights, ids = args
                    if seed == 75:
                        original = args
                    else:
                        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(args[:-1], original[:-1])))
                        self.assertTrue(torch.equal(ids, original[-1]))
                    self.assertTrue((ids.sort(dim=-1).values.diff(dim=-1) > 0).all())
                    torch.testing.assert_close(weights.sum(-1), torch.ones(len(x)))
                    saved = tuple(t.clone() for t in args)
                    for variant in indexed.variants(case):
                        fn = indexed.build(case, variant)
                        indexed.check(fn(*args), ref)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, saved)))
                        with self.assertRaises(AssertionError):
                            indexed.check(fn(x, gate_up, down, weights, ids.roll(1, -1)), ref)
                        # 补偿缩小 H 后的门控振幅，确保换序样本可分辨。
                        g, u = gate_up.chunk(2, dim=1)
                        right = fn(x * 32, gate_up, down, weights, ids)
                        wrong = fn(x * 32, torch.cat((u, g), dim=1), down, weights, ids)
                        with self.assertRaises(AssertionError):
                            indexed.check(wrong, right)

    def test_tolerances(self):
        expected = torch.tensor([1., 0.])
        with self.assertRaises(AssertionError):
            indexed.check(torch.tensor([1., .011]), expected)
        with self.assertRaisesRegex(AssertionError, "normalized"):
            indexed.check(torch.tensor([1.018, 0.]), expected)

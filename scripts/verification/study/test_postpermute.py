"""MoE post-permute contract, inverse routing, and weight precision."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import postpermute as study
else:
    import postpermute as study


class PostPermute(unittest.TestCase):
    def test_workloads(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        rows = yaml.safe_load(spec.read_text("utf-8"))[study.OP]["workloads"]
        names = []
        for row in rows:
            self.assertIn("contiguous", row["layout"])
            self.assertIsNone(row.get("epilogue"))
            self.assertEqual(row["P"], row["T"] * row["K"])
            for dtype in row["dtype_cases"]:
                d = dtype["D"]
                self.assertEqual(row.get("out_dtype", d), d)
                case = f"{row['label']}-{d}"
                names.append(case)
                self.assertEqual(study.CASES[case], dict(shape=[row["P"], row["H"]],
                                 other_shape=[row["T"], row["K"]], dtype=d, backend="torch"))
        self.assertEqual(list(dict.fromkeys(names)), list(study.CASES))
        self.assertEqual(len(names), 9)
        ledger = json.loads((root / "scripts/verification/ledger/data/base.json").read_text("utf-8"))
        self.assertEqual([r["name"] for r in ledger["byOp"][study.OP]["cases"]], list(study.CASES))

    def test_full_size(self):
        for name in study.CASES:
            prev = None
            for seed in (75, 193):
                args, expected = study.inputs(name, seed)
                x, weights, ids = args
                self.assertEqual(weights.dtype, torch.float32)
                self.assertEqual(ids.dtype, torch.int32)
                self.assertTrue(torch.equal(ids.sort().values, torch.arange(len(x), dtype=torch.int32)))
                if prev is not None:
                    self.assertTrue(torch.equal(prev, ids))
                prev = ids
                for variant in study.variants(name):
                    out = study.build(name, variant)(*args)
                    study.check(out, expected)
                    self.assertTrue(torch.equal(out, expected))

    def test_cancellation(self):
        x = torch.tensor([[1024., 3.], [1024., 1.]], dtype=torch.bfloat16)
        weights = torch.tensor([[1.001, -1.]])
        ids = torch.tensor([1, 0], dtype=torch.int32)
        expected = torch.tensor([[1.024, -1.999]], dtype=x.dtype)
        for variant in study.variants("example"):
            run = study.build("example", variant)
            study.check(run(x, weights, ids), expected)
            with self.assertRaises(AssertionError):
                study.check(run(x, weights.bfloat16().float(), ids), expected)


if __name__ == "__main__":
    unittest.main()

"""核对 MHCPostFwdOp 的 Ascend 规格、交付用例和 CPU 双种子结果。"""
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import mhc_post
else:
    import mhc_post


class MHCPostTest(unittest.TestCase):
    def test_workloads(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/sequence_modeling.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[mhc_post.OP]["workloads"]
        delivered = root / "operators" / mhc_post.OP / "perf/per_case.json"
        perf = json.loads(delivered.read_text(encoding="utf-8"))["cases"]
        data = root / "scripts/verification/ledger/data/extra-team.json"
        ledger = json.loads(data.read_text(encoding="utf-8"))[mhc_post.OP]["cases"]
        self.assertEqual(list(mhc_post.CASES), [r["case"] for r in perf])
        self.assertEqual(list(mhc_post.CASES), [r["name"] for r in ledger])
        self.assertEqual(list(mhc_post.CASES), [r["label"] for r in rows])
        for row in rows:
            cfg = mhc_post.CASES[row["label"]]
            self.assertEqual(cfg["shape"], [row["B"], row["c_x"]])
            self.assertEqual(cfg["streams"], row["n"])

    def test_full_shapes_both_seeds(self):
        for case in mhc_post.CASES:
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed):
                    args, expected = mhc_post.inputs(case, seed)
                    original = [x.clone() for x in args]
                    self.assertEqual([x.dtype for x in args], [torch.bfloat16, torch.float32, torch.bfloat16])
                    self.assertEqual(expected.shape, args[2].shape)
                    for variant in mhc_post.variants(case):
                        mhc_post.check(mhc_post.build(case, variant)(*args), expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, original)))
        for invalid in (expected + 1, expected.float(), expected.flatten()):
            with self.assertRaises(AssertionError):
                mhc_post.check(invalid, expected)


if __name__ == "__main__":
    unittest.main()

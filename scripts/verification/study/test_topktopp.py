"""Check the frozen workloads, exact TopK-to-TopP composition and both cutoffs."""
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import topktopp as study
else:
    import topktopp as study


class TopKTopP(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/sampling.yaml"
        rows = yaml.safe_load(spec.read_text("utf-8"))[study.OP]["workloads"]
        expected = {}
        for row in rows:
            ks = row["k_list"]
            if isinstance(ks, str):
                k, n = map(int, re.fullmatch(r"repeat\((\d+), (\d+)\)", ks).groups())
                ks = [k] * n
            for entry in row["dtype_cases"]:
                dtype = entry["T"]
                expected[f"{row['label']}-{dtype}"] = dict(shape=[len(ks), row["V"]], dtype=dtype,
                                                          ks=ks, backend="torch")
        self.assertEqual(study.CASES, expected)
        ledger = json.loads((root / "scripts/verification/ledger/data/base.json").read_text("utf-8"))
        self.assertEqual(list(study.CASES), [r["name"] for r in ledger["byOp"][study.OP]["cases"]])

    def test_seeded_and_mixed(self):
        for case, cfg in study.CASES.items():
            n = min(17, cfg["shape"][0])
            with patch.dict(cfg, {"shape": [n, cfg["shape"][1]], "ks": cfg["ks"][:n]}):
                for seed in (75, 193):
                    args, expected = study.inputs(case, seed)
                    x, k, p = args
                    self.assertTrue(((p >= .5) & (p < .95)).all())
                    self.assertEqual(k.tolist(), cfg["ks"])
                    original = [v.clone() for v in args]
                    for variant in study.variants(case):
                        study.check(study.build(case, variant)(x, k, p), expected)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, original)))

    def test_renormalize_and_ties_beyond_k(self):
        # First row keeps both tied maxima even for k=1. For row 2, only
        # re-normalizing over the two survivors gives the first token > 60%.
        x = torch.tensor([[0., -0., -3., -4.], [1., 0., -.1, -.1], [0., 0., 0., -1.]])
        k = torch.tensor([1, 2, 2], dtype=torch.int32)
        p = torch.tensor([.9, .6, .99])
        expected = x.clone()
        expected[0, 2:] = expected[1, 1:] = expected[2, 3:] = -torch.inf
        cfg = dict(shape=list(x.shape), ks=k.tolist())
        with patch.dict(study.CASES, {"ties": cfg}):
            for variant in study.variants("ties"):
                study.check(study.build("ties", variant)(x, k, p), expected)
            with self.assertRaises(AssertionError):
                study.check(expected.clone().abs().masked_fill(expected.isneginf(), -torch.inf), expected)


if __name__ == "__main__":
    unittest.main()

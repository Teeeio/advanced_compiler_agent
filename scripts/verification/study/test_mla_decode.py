"""Check the MLA manifest, exact random streams, sharing and positional channels."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import mla_decode as study
else:
    import mla_decode as study


class TestMLADecode(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        historical = json.loads(ledger.read_text("utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [x["name"] for x in historical if not x["name"].startswith("mla-b128-")])
        self.assertEqual(len(study.CASES), 18)
        for row in rows:
            if row["label"].startswith("mla-b128-"):
                continue
            for dtype in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{dtype['T']}"]
                self.assertEqual(cfg["shape"], [row["B"], row["N_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["H"], row["D"]])
                self.assertEqual(cfg["pe"], row["PE"])
                self.assertEqual(cfg["dtype"], dtype["T"])
                self.assertEqual(row["N_kv"] % 64, 0)

    def test_seed_streams_and_full_shapes(self):
        for case in ("ds-v3-single-request-float16", "mla-tp-b2-bfloat16"):
            for seed in (75, 193):
                args, ref = study.inputs(case, seed)
                gen = torch.Generator().manual_seed(seed)
                for x in args:
                    self.assertTrue(torch.equal(x, torch.randn(x.shape, generator=gen).to(x.dtype)))
                for variant in study.variants(case):
                    study.check(study.build(case, variant)(*args), ref)

    def test_position_ablation_and_negative_control(self):
        case = "mla-tp-b1-float16"
        args, ref = study.inputs(case, 75)
        for variant in study.variants(case):
            for index in (0, 1, 3):
                mutated = list(args)
                mutated[index] = torch.zeros_like(mutated[index])
                with self.assertRaises(AssertionError):
                    study.check(study.build(case, variant)(*mutated), ref)


if __name__ == "__main__":
    unittest.main()

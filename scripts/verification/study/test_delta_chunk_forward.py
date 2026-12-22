import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import delta_chunk_forward as study
else:
    import delta_chunk_forward as study


class DeltaForward(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[study.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases])
        self.assertEqual(sum(len(r["dtype_cases"]) for r in rows), len(study.CASES))
        for row in rows:
            for dtype in row["dtype_cases"]:
                cfg = study.CASES[f'{row["label"]}-{dtype["T"]}']
                self.assertEqual(cfg["shape"], [row[k] for k in ("B", "H", "L", "DK")])
                self.assertEqual(cfg["shape"][-1], row["DV"])
                self.assertEqual(cfg["chunk_size"], row["chunk_size"])
                self.assertEqual(cfg["dtype"], dtype["T"])

    def test_six_outputs_and_two_seeds(self):
        for case in ("train-2k-float16", "deltanet-1.3b-train-bfloat16"):
            for seed in (75, 193):
                args, expected = study.inputs(case, seed)
                b, h, length, d = args[0].shape
                for name in study.variants(case):
                    out = study.build(case, name)(*args)
                    self.assertEqual(len(out), 6)
                    self.assertEqual(out[1].shape, (b, h, length // 64 + 1, d, d))
                    self.assertEqual(out[1].dtype, torch.float32)
                    self.assertEqual(out[1][:, :, 0].count_nonzero(), 0)
                    self.assertEqual(out[2].shape, (b, h, length, 64))
                    self.assertNotEqual(out[2].data_ptr(), out[3].data_ptr())
                    study.check(out, expected)

    def test_corruption_of_any_output_fails(self):
        _, expected = study.inputs("deltanet-1.3b-train-bfloat16", 75)
        for i in range(6):
            bad = list(expected)
            bad[i] = torch.zeros_like(expected[i])
            with self.subTest(output=i), self.assertRaises(AssertionError):
                study.check(bad, expected)

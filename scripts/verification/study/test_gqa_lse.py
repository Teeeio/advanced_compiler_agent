"""Check historical IDs, natural-log statistics and output-dtype tolerances."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_lse as study
else:
    import gqa_lse as study


class TestDenseLSE(unittest.TestCase):
    def test_manifest(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        data = root / "scripts/verification/ledger/data/extra-team.json"
        ledger = json.loads(data.read_text("utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in ledger])
        self.assertEqual(len(study.CASES), 6)
        for row in rows:
            self.assertTrue(row["is_causal"])
            for dtype in row["dtype_cases"]:
                suffix = {"float16": "fp16", "bfloat16": "bf16"}[dtype["T"]]
                cfg = study.CASES[f"{row['label']}-{suffix}"]
                self.assertEqual(cfg["shape"], [row["B"], row["S_q"], row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["dtype"], dtype["T"])

    def test_short(self):
        for suffix in ("fp16", "bf16"):
            name = f"llama-8b-short-{suffix}"
            args, ref = study.inputs(name, 193)
            self.assertEqual(ref[1].shape, (4, 32, 512))
            self.assertEqual(ref[1].dtype, torch.float32)
            q, k, v = args
            # Compare a full sequence against expanded KV and explicit triangular masking.
            key, value = [x[0].float().repeat_interleave(4, 1).transpose(0, 1) for x in (k, v)]
            scores = q[0].float().transpose(0, 1) @ key.transpose(1, 2) * 128**-0.5
            scores.masked_fill_(torch.ones(512, 512, dtype=torch.bool).triu(1), -torch.inf)
            expanded = (scores.softmax(-1) @ value).transpose(0, 1).to(q.dtype), scores.logsumexp(-1)
            study.check((ref[0][0], ref[1][0]), expanded)
            for variant in study.variants(name):
                study.check(study.build(name, variant)(*args), ref)
            with self.assertRaises(AssertionError):
                study.check((ref[0], ref[1] + 1), ref)


if __name__ == "__main__":
    unittest.main()

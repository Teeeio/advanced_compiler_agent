import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import mla_paged as study
else:
    import mla_paged as study


class TestPagedMLA(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        data = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(data.read_text("utf8"))["byOp"][study.OP]["cases"]
        excluded = ("ds-v3-32k", "kimi-k2-fp8")
        self.assertEqual(list(study.CASES), [x["name"] for x in cases if not x["name"].startswith(excluded)])
        self.assertEqual(len(study.CASES), 4)
        for row in rows:
            if row["label"] in excluded:
                continue
            for dtype in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{dtype['T']}-{dtype['KV']}"]
                lengths = cfg["lengths"]
                self.assertEqual(cfg["shape"], [row["NP"], row["PS"], row["DK"]])
                self.assertEqual(cfg["other_shape"], [len(lengths), row["S_q"], row["H"], row["DK"]])
                self.assertEqual(cfg["rank"], row["kv_lora_rank"])
                self.assertEqual(cfg["width"], row["W"])
                self.assertEqual(row["cache_lens"], lengths if len(set(lengths)) > 1
                                 else f"repeat({lengths[0]}, {len(lengths)})")

    def test_ragged(self):
        name = "ds-v3-ragged-bfloat16-bfloat16"
        for seed in (75, 193):
            args, expected = study.inputs(name, seed)
            q, cache, table, lengths = args
            self.assertEqual(lengths[1].item(), 1)
            # Exactly one visible key means all 128 heads return its latent prefix.
            latent = cache[table[1, 0], 0, :512]
            self.assertTrue(torch.equal(expected[0][1, 0], latent.expand(128, 512)))
            for variant in study.variants(name):
                study.check(study.build(name, variant)(*args), expected)

    def test_normalized_error_and_lse(self):
        ref = torch.zeros(16, dtype=torch.float16)
        lse = torch.zeros(16)
        with self.assertRaisesRegex(AssertionError, "normalized"):
            study.check((ref + 1e-4, lse), (ref, lse))
        with self.assertRaises(AssertionError):
            study.check((ref, lse + .00021), (ref, lse))


if __name__ == "__main__":
    unittest.main()

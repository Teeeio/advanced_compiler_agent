"""Manifest and behavioral checks for the 16-bit single-token subset."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_paged as study
else:
    import gqa_paged as study


class TestPagedGQA(unittest.TestCase):
    def test_coverage(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        data = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(data.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [x["name"] for x in cases if x["name"] in study.CASES])
        self.assertEqual(len(study.CASES), 15)
        for row in rows:
            for pair in row["dtype_cases"]:
                key = f"{row['label']}-{pair['T']}-{pair['KV']}"
                if key not in study.CASES:
                    continue
                cfg = study.CASES[key]
                b = row["T_q"]
                self.assertEqual(cfg["shape"], [row["NP"], row["PS"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["other_shape"], [b, row["H"], row["D"]])
                self.assertEqual(cfg["width"], row["W"])
                self.assertEqual(cfg["softcap"], row.get("softcap", 0))
                self.assertEqual(cfg["rope"], row.get("pos_encoding_mode") == "rope")
                self.assertEqual(cfg["sinks"], "sinks" in row.get("some", []))
                self.assertIn(row["q_lens"], ([1] * b, f"repeat(1, {b})"))
                length = cfg["length"]
                self.assertIn(row["cache_lens"], ([length] * b, f"repeat({length}, {b})"))

    def test_native_shapes(self):
        for case in ("llama-8b-rope-decode-float16-float16", "gpt-oss-sink-decode-bfloat16-bfloat16"):
            args, ref = study.inputs(case, 75)
            for variant in study.variants(case):
                study.check(study.build(case, variant)(*args), ref)

    def test_last_partial_page(self):
        case = "gpt-oss-sink-decode-bfloat16-bfloat16"
        (q, k, v, table, lengths, cu, sinks), _ = study.inputs(case, 193)
        # Zero logits and a zero sink make the sink one extra unit of probability mass.
        q.zero_()
        sinks.zero_()
        v.fill_(1)
        lengths[0] = 1
        expected = torch.ones_like(q)
        expected[0].fill_(.5)
        for variant in study.variants(case):
            got = study.build(case, variant)(q, k, v, table, lengths, cu, sinks)
            self.assertTrue(torch.equal(got, expected))


if __name__ == "__main__":
    unittest.main()

"""核对 BF16 输入清单、窗口边界、原零查询反例及归一化误差。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import lightning_index as study
else:
    import lightning_index as study


class LightningIndexTest(unittest.TestCase):
    def test_only_manifest_bf16(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention_indexing.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf8"))[study.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_text(encoding="utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases if c["name"].endswith("-bfloat16")])
        for row in rows:
            if row["dtype_cases"] != [{"T": "bfloat16"}]:
                continue
            cfg = study.CASES[row["label"] + "-bfloat16"]
            self.assertTrue(row["clean_logits"])
            self.assertNotIn("index_k_scale", row.get("some", []))
            self.assertEqual(cfg["shape"], [row["B"], row["S"], row["H"], row["D"]])
            self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["G"], row["D"]])
            self.assertEqual(cfg["dtype"], "bfloat16")
            self.assertEqual(cfg["first"], row["first"])
            n = cfg["segment"]
            self.assertEqual(row["seq_lens"], [n] if n == row["S_kv"] else f"repeat({n}, {row['S_kv']//n})")

    def test_packed_and_partial_segments(self):
        for case, (first, segment) in (("chunk-prefill-bfloat16", (128, 64)),
                                        ("context-chunk-bfloat16", (128, 256))):
            with patch.dict(study.CASES[case], shape=[1, 128, 32, 64], other_shape=[1, 256, 1, 64],
                            first=first, segment=segment, chunks=2):
                for seed in (75, 193):
                    args, expected = study.inputs(case, seed)
                    q, k, w, ks, ke = args
                    self.assertEqual((q.dtype, k.dtype, w.dtype), (torch.bfloat16, torch.bfloat16, torch.float32))
                    self.assertEqual(ks[64], 192 if segment == 64 else 0)
                    self.assertEqual(ke[64], 193)
                    scores = torch.einsum("bshd,bngd->bshn", q.float(), k.float())
                    logits = (scores.relu() * w[None, :, :, None]).sum(2)
                    col = torch.arange(256)
                    mask = (col < ks[:, None]) | (col >= ke[:, None])
                    oracle = (logits.masked_fill(mask, -torch.inf).unsqueeze(-1),)
                    study.check(expected, oracle)
                    saved = [x.clone() for x in args]
                    for name in study.variants(case):
                        fn = study.build(case, name)
                        study.check(fn(*args), oracle)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                        with self.assertRaises(AssertionError):
                            study.check(fn(torch.zeros_like(q), *args[1:]), oracle)

    def test_normalized_error_and_sentinels(self):
        expected = (torch.tensor([-torch.inf, 1.]),)
        study.check((torch.tensor([-torch.inf, 1.04]),), expected)
        for wrong in ((-torch.inf, 1.05), (torch.inf, 1.), (0., 1.), (torch.nan, 1.)):
            with self.assertRaises(AssertionError):
                study.check((torch.tensor(wrong),), expected)

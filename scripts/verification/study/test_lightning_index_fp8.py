import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from study import lightning_index_fp8 as m


class FP8Index(unittest.TestCase):
    def test_cases_match_ascend_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention_indexing.yaml"
        rows = yaml.safe_load(spec.read_text("utf8"))[m.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_text("utf8"))[m.OP]["cases"]
        self.assertEqual(set(m.CASES), {c["name"] for c in cases if c["name"].endswith("-float8_e4m3fn")})
        fp8 = {row["label"] + "-float8_e4m3fn": row for row in rows if row["dtype_cases"] == [{"T": "float8_e4m3fn"}]}
        self.assertEqual(set(m.CASES), set(fp8))
        for name, cfg in m.CASES.items():
            row = fp8[name]
            self.assertTrue(row["clean_logits"])
            self.assertEqual(cfg["shape"], [row[key] for key in ("B", "S", "H", "D")])
            self.assertEqual(cfg["other_shape"], [row[key] for key in ("B", "S_kv", "G", "D")])
            self.assertEqual(cfg["scale"], "index_k_scale" in row.get("some", ()))
            self.assertEqual(row["first"], row["S_kv"] - row["S"])
            seg = cfg["segment"]
            self.assertEqual(row["seq_lens"], [seg] if seg == row["S_kv"] else f"repeat({seg}, {row['S_kv']//seg})")
            self.assertEqual(min(row["S"], seg) % (row["S"] // cfg["chunks"]), 0)

    def test_packed_rows_scale_and_mask(self):
        for label, segment in (("chunk-prefill", 32), ("chunk-prefill-kscale", 32), ("index-q2048-ctx4096", 128)):
            name = label + "-float8_e4m3fn"
            with patch.dict(m.CASES[name], shape=[1, 64, 8, 16], other_shape=[1, 128, 1, 16],
                            segment=segment, chunks=4):
                for seed in (75, 193):
                    args, ref = m.inputs(name, seed)
                    q, k, w, start, end, *scale = args
                    self.assertEqual((q.dtype, k.dtype), (torch.float8_e4m3fn,) * 2)
                    keys = k.float() * scale[0].unsqueeze(-1) if scale else k.float()
                    scores = torch.einsum("bshd,bngd->bshn", q.float(), keys)
                    logits = (scores.relu() * w[None, :, :, None]).sum(2)
                    col = torch.arange(128)
                    mask = (col < start[:, None]) | (col >= end[:, None])
                    expected = (logits.masked_fill(mask, -torch.inf).unsqueeze(-1),)
                    m.check(ref, expected)
                    for variant in m.variants(name):
                        fn = m.build(name, variant)
                        m.check(fn(*args), expected)
                        with self.assertRaises(AssertionError):
                            m.check(fn(torch.zeros_like(q), *args[1:]), expected)

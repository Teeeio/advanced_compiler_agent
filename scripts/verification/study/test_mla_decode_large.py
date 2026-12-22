import json
from math import prod
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import mla_decode, mla_decode_large as study
else:
    import mla_decode
    import mla_decode_large as study


class TestLargeMLADecode(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_text("utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases if c["name"].startswith("mla-b128-")])
        self.assertEqual(len(study.CASES), 8)
        self.assertFalse(study.CASES.keys() & mla_decode.CASES.keys())
        self.assertEqual(study.CASES.keys() | mla_decode.CASES.keys(), {c["name"] for c in cases})
        for row in rows:
            if row["B"] != 128:
                continue
            for pair in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{pair['T']}"]
                self.assertEqual(cfg["dtype"], pair["T"])
                self.assertEqual(cfg["shape"], [row["B"], row["N_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["H"], row["D"]])
                self.assertEqual(cfg["pe"], row["PE"])
                self.assertEqual(row["N_kv"] % 64, 0)
                self.assertEqual(row["B"] % cfg["chunks"], 0)
                self.assertEqual(prod(cfg["shape"]) // cfg["chunks"], 1 << 26)

    def test_two_seeds_and_chunks(self):
        for dtype in ("float16", "bfloat16"):
            cfg = dict(shape=[8, 256, 1, 512], other_shape=[8, 128, 512], pe=64, dtype=dtype, chunks=4)
            with patch.dict(study.CASES, small=cfg):
                for seed in (75, 193):
                    args, ref = study.inputs("small", seed)
                    g = torch.Generator().manual_seed(seed)
                    for x in args:
                        self.assertTrue(torch.equal(x, torch.randn(x.shape, generator=g).to(x.dtype)))
                    q, pe, kv, kp = args
                    keys = torch.cat((kv, kp), -1).squeeze(2).float()
                    score = torch.cat((q, pe), -1).float() @ keys.transpose(1, 2)
                    expected = (score / 24).softmax(-1) @ kv[:, :, 0].float()
                    study.check(ref, expected.to(q.dtype))
                    for name in study.variants("small"):
                        run = study.build("small", name)
                        study.check(run(*args), ref)
                        with self.assertRaises(AssertionError):
                            study.check(run(torch.zeros_like(q), pe, kv, kp), ref)

    def test_rng_over_chunk_boundary(self):
        cfg = dict(shape=[2, 16448, 1, 512], other_shape=[2, 2, 512], pe=64, dtype="bfloat16", chunks=2)
        with patch.dict(study.CASES, split=cfg):
            args, _ = study.inputs("split", 75)
            g = torch.Generator().manual_seed(75)
            for x in args:
                self.assertTrue(torch.equal(x, torch.randn(x.shape, generator=g).to(x.dtype)))

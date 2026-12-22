import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import dsa_long as study, dsa_long_a, dsa_long_b, dsa_long_c, dsa_long_d, dsa_long_e, dsa_long_f
else:
    import dsa_long as study, dsa_long_a, dsa_long_b, dsa_long_c, dsa_long_d, dsa_long_e, dsa_long_f


class LongDSATest(unittest.TestCase):
    def test_batches_match_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        batches = (dsa_long_a, dsa_long_b, dsa_long_c, dsa_long_d, dsa_long_e, dsa_long_f)
        scheduled = [name for batch in batches for name in batch.CASES]
        self.assertCountEqual(scheduled, [c["name"] for c in cases if c["name"].startswith("mla-")])
        self.assertCountEqual(scheduled, study.ALL)
        spec = root / "TileOPs/src/tileops/manifest/spec/attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        self.assertEqual(entry["signature"]["inputs"]["indices"]["values"],
                         "causal_topk_indices(B, S, H_kv, K, S_kv, q_start_index_s, stride_kv)")
        rows = [r for r in entry["workloads"] if r["label"].startswith("mla-")]
        self.assertEqual(len(rows), len(scheduled))
        for row in rows:
            dim = row["D"] + row["dim_tail"]
            self.assertEqual(row["dtype_cases"], [{"T": "bfloat16"}])
            cfg = study.ALL[row["label"] + "-bfloat16"]
            self.assertEqual(cfg["shape"], [row["B"], row["S"], row["H"], dim])
            self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H_kv"], dim])
            self.assertEqual(cfg["value_dim"], row["D"])
            self.assertEqual(cfg["dtype"], "bfloat16")
            self.assertEqual(cfg["start"], row["q_start_index_s"])
            self.assertEqual(cfg["topk"], row["K"])
            self.assertEqual(row["stride_kv"], 1)
            self.assertGreaterEqual(cfg["start"], cfg["topk"])
            self.assertEqual(cfg["start"] + row["S"], row["S_kv"])
            self.assertTrue(cfg["large"])
            self.assertEqual(row["S"] % cfg["chunks"], 0)
            # 单个 FP32 KV 块的最大存储占用。
            self.assertLessEqual(row["S"] // cfg["chunks"] * row["K"] * dim * 4, 576 << 20)

    def test_two_seeds_and_sparse_selection(self):
        for dim in (8, 12):
            cfg = dict(shape=[1, 8, 3, dim], other_shape=[1, 16, 1, dim], start=8, topk=8,
                       value_dim=8, chunks=4)
            with patch.dict(study.ALL, small=cfg):
                first, ref = study.inputs("small", 75)
                second, ref2 = study.inputs("small", 193)
                q, cache, ids = first
                self.assertTrue(torch.equal(ids, second[2]))
                self.assertFalse(torch.equal(q, second[0]))
                self.assertFalse(torch.equal(cache, second[1]))
                for t in range(8):
                    row = ids[0, t, 0]
                    self.assertEqual(row.unique().numel(), 8)
                    self.assertTrue(((0 <= row) & (row < 8 + t)).all())

                # 首行仅键 0 和 8 可见。重复键只计一次，其余行全部无效。
                custom = torch.full_like(ids, 16)
                custom[0, 0, 0] = torch.tensor([8, -1, 0, 8, 9, 8, 16, 1 << 30])
                original = custom.clone()
                key = cache[0, [0, 8], 0].float()
                prob = ((q[0, 0].float() @ key.T) * dim**-0.5).softmax(-1)
                expected = (prob @ key[:, :8]).to(q.dtype)
                for variant in study.variants("small"):
                    run = study.build("small", variant)
                    study.check(run(*first), ref)
                    study.check(run(*second), ref2)
                    out = run(q, cache, custom)
                    study.check(out[0, 0], expected)
                    self.assertEqual(torch.count_nonzero(out[:, 1:]), 0)
                    self.assertTrue(torch.equal(custom, original))

    def test_tolerance_applies_to_last_block(self):
        ref = torch.zeros((1 << 20) + 1, dtype=torch.bfloat16)
        actual = ref.clone()
        actual[-1] = 0.017
        with self.assertRaises(AssertionError):
            study.check(actual, ref)

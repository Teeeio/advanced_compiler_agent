import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import dsa_dense as study
else:
    import dsa_dense as study


class DenseDSATest(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases if c["name"].startswith("ds-v32-")])
        for tree, name in (("TileOPs", study.OP), ("TileOPs-ascend950", "DSADecodeWithKVCacheFwdOp")):
            spec = root / tree / "src/tileops/manifest/spec/attention.yaml"
            entry = yaml.safe_load(spec.read_text("utf8"))[name]
            self.assertEqual(entry["signature"]["inputs"]["indices"]["values"],
                             "causal_topk_indices(B, S, H_kv, K, S_kv, q_start_index_s, stride_kv)")
            rows = [row for row in entry["workloads"] if row["label"].startswith("ds-v32-")]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["stride_kv"], 1)
                for dt in row["dtype_cases"]:
                    cfg = study.CASES[f"{row['label']}-{dt['T']}"]
                    dim = row["D"] + row["dim_tail"]
                    self.assertEqual(cfg["shape"], [row["B"], row["S"], row["H"], dim])
                    self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H_kv"], dim])
                    self.assertEqual(cfg["value_dim"], row["D"])
                    self.assertEqual(cfg["topk"], row["K"])
                    self.assertEqual(cfg["start"], row["q_start_index_s"])
                    self.assertEqual(cfg["dtype"], dt["T"])
                    self.assertLess(cfg["start"], cfg["topk"])

    def test_selection(self):
        for dtype in ("float16", "bfloat16"):
            cfg = dict(shape=[1, 8, 3, 12], other_shape=[1, 32, 1, 12], topk=16, start=8,
                       value_dim=8, dtype=dtype, chunks=4)
            with patch.dict(study.CASES, small=cfg):
                (q, cache, ids), ref = study.inputs("small", 75)
                (q2, cache2, ids2), ref2 = study.inputs("small", 193)
                self.assertTrue(torch.equal(ids, ids2))
                self.assertFalse(torch.equal(q, q2))
                self.assertFalse(torch.equal(cache, cache2))
                for i in range(8):
                    valid = ids[0, i, 0]
                    self.assertEqual(sorted(valid.tolist()), list(range(8 + i)) + [32] * (8 - i))
                for name in study.variants("small"):
                    run = study.build("small", name)
                    study.check(run(q, cache, ids), ref)
                    study.check(run(q2, cache2, ids2), ref2)
                    # 只选两个有效键，含因果边界、重复、未来、越界及整行无效。
                    custom = torch.full_like(ids, 32)
                    custom[0, 0, 0, :6] = torch.tensor([1, 8, 1, 9, -1, 1 << 30])
                    out = run(q, cache, custom)
                    key = cache[0, [1, 8], 0].float()
                    prob = ((q[0, 0].float() @ key.T) * 12**-0.5).softmax(-1)
                    study.check(out[0, 0], (prob @ key[:, :8]).to(q.dtype))
                    self.assertEqual(torch.count_nonzero(out[:, 1:]), 0)

    def test_rejects_precision_error(self):
        for dtype, delta in ((torch.float16, 0.0021), (torch.bfloat16, 0.017)):
            ref = torch.zeros(4, dtype=dtype)
            with self.assertRaises(AssertionError):
                study.check(ref + delta, ref)

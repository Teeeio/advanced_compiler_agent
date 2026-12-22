import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_varlen as study
else:
    import gqa_varlen as study


class TestVarlen(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        data = root / "scripts/verification/ledger/data/base.json"
        ledger = json.loads(data.read_text("utf8"))["byOp"][study.OP]["cases"]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        self.assertEqual(list(study.CASES), [x["name"] for x in ledger if x["name"] in study.CASES])
        self.assertEqual(len(study.CASES), 14)
        for row in rows:
            for pair in row["dtype_cases"]:
                name = f"{row['label']}-{pair['T']}"
                if name not in study.CASES:
                    continue
                cfg = study.CASES[name]
                self.assertTrue(row["is_causal"])
                self.assertEqual(cfg["shape"], [row["T_q"], row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["T_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["dtype"], pair["T"])
                self.assertEqual(cfg["window"], row.get("window_size_left", -1))
                lengths = cfg["kv_lengths"]
                self.assertEqual(row["q_lens"], f"repeat(512, {len(lengths)})")
                self.assertEqual(row["kv_lens"], lengths if len(set(lengths)) > 1
                                 else f"repeat({lengths[0]}, {len(lengths)})")

    def test_rectangular(self):
        case = "llama-8b-q-lt-kv-float16"
        args, expected = study.inputs(case, 193)
        self.assertEqual(args[-2].tolist(), [0, 512, 1024])
        self.assertEqual(args[-1].tolist(), [0, 1024, 3072])
        for variant in study.variants(case):
            study.check(study.build(case, variant)(*args), expected)

    def test_window_edge_and_segment_boundary(self):
        case = "llama-8b-short-w256-bfloat16"
        (q, k, v, cu_q, cu_kv), _ = study.inputs(case, 75)
        q.zero_()
        v.zero_()
        v[0].fill_(1)
        for variant in study.variants(case):
            got = study.build(case, variant)(q, k, v, cu_q, cu_kv)
            self.assertTrue(torch.all(got[256] > 0))
            self.assertEqual(int(torch.count_nonzero(got[257:])), 0)
        with self.assertRaises(AssertionError):
            study.check(torch.tensor([.012], dtype=q.dtype), torch.zeros(1, dtype=q.dtype))


if __name__ == "__main__":
    unittest.main()

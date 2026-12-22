import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_dense_bwd as study
else:
    import gqa_dense_bwd as study


class TestDenseBwd(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        data = root / "scripts/verification/ledger/data/extra-cases.json"
        ledger = json.loads(data.read_text("utf8"))[study.OP]["cases"]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(path.read_text("utf8"))[study.OP]["workloads"]
        self.assertEqual(list(study.CASES), [x["name"] for x in ledger if "-short" in x["name"]])
        self.assertEqual(len(study.CASES), 8)
        for row in rows:
            if row["S"] != 512:
                continue
            self.assertTrue(row["is_causal"])
            for pair in row["dtype_cases"]:
                case = study.CASES[f"{row['label']}-{pair['T']}"]
                self.assertEqual(case["shape"], [row["B"], row["S"], row["H"], row["D"]])
                self.assertEqual(case["other_shape"], [row["B"], row["S"], row["H_kv"], row["D"]])
                self.assertEqual(case["dtype"], pair["T"])

    def test_all_gradients(self):
        case = "llama-8b-short-float16"
        args, ref = study.inputs(case, 75)
        do, q, k, v, o, lse = args
        # The first causal row has only key zero, hence O=V and dQ=0.
        self.assertTrue(torch.equal(o[:, 0], v[:, 0].repeat_interleave(4, 1)))
        self.assertEqual(int(torch.count_nonzero(ref[0][:, 0])), 0)
        self.assertEqual(lse.shape, (4, 32, 512))
        for variant in study.variants(case):
            study.check(study.build(case, variant)(*args), ref)
        with self.assertRaises(AssertionError):
            study.check((ref[0], ref[2], ref[1]), ref)
        with self.assertRaises(AssertionError):
            study.check(tuple(torch.zeros_like(t) for t in ref), ref)

    def test_tolerances(self):
        for dtype, over in ((torch.float16, .0051), (torch.bfloat16, .0162)):
            zero = torch.zeros(3, dtype=dtype)
            with self.assertRaises(AssertionError):
                study.check((zero + over, zero, zero), (zero, zero, zero))


if __name__ == "__main__":
    unittest.main()

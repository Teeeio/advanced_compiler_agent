"""Check GQABwdOp's distinct input order, base-2 state and Math SDPA gradients."""
import json
import math
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_bwd as study
else:
    import gqa_bwd as study


class GQABwdTest(unittest.TestCase):
    def test_manifest_and_historical_ids(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        historical = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        manifest = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        spec = yaml.safe_load(manifest.read_text("utf8"))[study.OP]
        self.assertEqual(list(spec["signature"]["inputs"]), ["q", "k", "v", "o", "do", "lse"])
        self.assertEqual(list(study.CASES), [x["name"] for x in historical if "-short" in x["name"]])
        self.assertEqual(len(study.CASES), 8)
        for row in spec["workloads"]:
            if row["S"] != 512:
                continue
            self.assertTrue(row["is_causal"])
            for pair in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{pair['T']}"]
                self.assertEqual(cfg["shape"], [row["B"], row["S"], row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["S"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["dtype"], pair["T"])

    def test_saved_state_and_gradients(self):
        case = "llama-8b-short-float16"
        args, ref = study.inputs(case, 75)
        q, k, v, o, do, lse = args
        gen = torch.Generator().manual_seed(75)
        for t in (q, k, v, do):
            self.assertTrue(torch.equal(t, torch.randn(t.shape, dtype=t.dtype, generator=gen)))
        self.assertEqual(lse.shape, (4, 32, 512))
        self.assertTrue(torch.equal(o[:, 0], v[:, 0].repeat_interleave(4, 1)))
        score0 = (q[:, 0].float() * k[:, 0].repeat_interleave(4, 1).float()).sum(-1)
        torch.testing.assert_close(lse[:, :, 0], score0 * 128**-0.5 * math.log2(math.e))
        for variant in study.variants(case):
            study.check(study.build(case, variant)(*args), ref)
        # Supplying a natural-log LSE must change the result of the saved-LSE arm.
        with self.assertRaises(AssertionError):
            study.check(study.build(case, "torch_log2_lse")(*args[:-1], lse * math.log(2)), ref)

    def test_each_output_checked(self):
        for dtype, error in ((torch.float16, .0051), (torch.bfloat16, .0162)):
            ref = tuple(torch.zeros(4, dtype=dtype) for _ in range(3))
            for i in range(3):
                got = list(ref)
                got[i] = got[i] + error
                with self.assertRaises(AssertionError):
                    study.check(tuple(got), ref)


if __name__ == "__main__":
    unittest.main()

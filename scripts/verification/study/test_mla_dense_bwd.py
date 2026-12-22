"""MLADenseBwdOp metadata and guard checks. Full CPU replay via this file directly."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import mla_dense_bwd as study
else:
    import mla_dense_bwd as study


class MLADenseBwdTest(unittest.TestCase):
    def test_lite_identity(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        perf = root / "operators/MLADenseBwdOp/perf/perf.json"
        historical = json.loads(perf.read_text("utf8"))["cases"]
        manifest = root / "TileOPs/src/tileops/manifest/spec/attention.yaml"
        spec = yaml.safe_load(manifest.read_text("utf8"))[study.OP]
        name = "ds-v2-lite-3k-bfloat16"
        cfg = study.CASES[name]
        self.assertEqual(list(study.CASES), [name])
        self.assertIn(name, [x["name"] for x in cases])
        self.assertEqual(list(spec["signature"]["inputs"]), ["do", "q", "k", "v", "o", "lse"])
        row = next(r for r in spec["workloads"] if r["label"] == "ds-v2-lite-3k")
        self.assertEqual(cfg["shape"], [row["B"], row["S_q"], row["H"], row["D_qk"]])
        self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H"], row["D_v"]])
        self.assertTrue(row["is_causal"])
        self.assertEqual(row["dtype_cases"], [{"T": cfg["dtype"]}])
        params = next(r["params"] for r in historical if r["label"] == row["label"])
        self.assertEqual(cfg["shape"], [params["batch"], params["seqlen_q"], params["heads"], params["dim_qk"]])
        self.assertEqual(cfg["other_shape"], [params["batch"], params["seqlen_kv"], params["heads"], params["dim_v"]])
        self.assertEqual(params["dtype"], cfg["dtype"])
        self.assertTrue(params["is_causal"])
        self.assertIsNone(params["sm_scale"])

    def test_checks_all_gradients_and_blocks(self):
        ref = tuple(torch.zeros((1 << 20) + 1, dtype=torch.bfloat16) for _ in range(3))
        for index in range(3):
            got = list(ref)
            got[index] = got[index].clone()
            got[index][-1] = .0162
            with self.assertRaises(AssertionError):
                study.check(tuple(got), ref)
        with self.assertRaises(ValueError):
            study.check(ref[:2], ref)


def full_replay():
    # Keep the ~1.4 GiB replay out of concurrent unit-test discovery.
    case = next(iter(study.CASES))
    for seed in (75, 193):
        args, expected = study.inputs(case, seed)
        do, q, k, v, o, lse = args
        assert lse.shape == (4, 16, 3072) and lse.dtype == torch.float32
        assert torch.equal(o[:, 0], v[:, 0])
        row0 = (q[:, 0].float() * k[:, 0].float()).sum(-1) * 192**-0.5
        torch.testing.assert_close(lse[:, :, 0], row0, rtol=1e-5, atol=1e-5)
        for variant in study.variants(case):
            study.check(study.build(case, variant)(*args), expected)
            print(case, seed, variant, "passed", flush=True)
        del args, expected, do, q, k, v, o, lse


if __name__ == "__main__":
    full_replay()
    unittest.main()

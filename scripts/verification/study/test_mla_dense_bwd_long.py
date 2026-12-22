import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import mla_dense_bwd, mla_dense_bwd_long as study
else:
    import mla_dense_bwd
    import mla_dense_bwd_long as study


class LongMLABackwardTest(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(path.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [x["name"] for x in cases if x["name"] not in mla_dense_bwd.CASES])
        self.assertEqual(len(study.CASES), 4)
        spec = root / "TileOPs/src/tileops/manifest/spec/attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        self.assertEqual(list(entry["signature"]["inputs"]), ["do", "q", "k", "v", "o", "lse"])
        self.assertEqual(list(entry["signature"]["outputs"]), ["dq", "dk", "dv"])
        for row in entry["workloads"]:
            for dt in row["dtype_cases"]:
                name = f"{row['label']}-{dt['T']}"
                if name in mla_dense_bwd.CASES:
                    continue
                cfg = study.CASES[name]
                self.assertEqual(cfg["shape"], [row["B"], row["S_q"], row["H"], row["D_qk"]])
                self.assertEqual(cfg["other_shape"], [row["B"], row["S_kv"], row["H"], row["D_v"]])
                self.assertEqual(cfg["dtype"], dt["T"])
                self.assertEqual(row["S_q"], row["S_kv"])
                self.assertTrue(row["is_causal"])
                self.assertIsNone(row.get("sm_scale"))
                self.assertEqual(cfg["chunks"], row["B"] * (row["H"] // 16) * (row["S_q"] // 1024))

    def test_gradient_order_and_boundaries(self):
        for b, s, h, seed, dtype in ((2, 1088, 2, 75, "float16"), (1, 128, 17, 193, "bfloat16")):
            cfg = dict(shape=[b, s, h, 192], other_shape=[b, s, h, 128], dtype=dtype)
            with patch.dict(study.CASES, small=cfg):
                args, expected = study.inputs("small", seed)
                do, q, k, v, o, lse = args
                gen = torch.Generator(device="cpu").manual_seed(seed)
                for x in (q, k, v, do):
                    self.assertTrue(torch.equal(x, torch.randn(x.shape, dtype=x.dtype, generator=gen)))
                self.assertEqual(lse.shape, (b, h, s))
                self.assertEqual(lse.dtype, torch.float32)
                self.assertTrue(torch.equal(o[:, 0], v[:, 0]))
                peak = (q[:, 0].float() * k[:, 0].float()).sum(-1) * 192**-0.5
                torch.testing.assert_close(lse[:, :, 0], peak, atol=1e-5, rtol=1e-5)
                for variant in study.variants("small"):
                    run = study.build("small", variant)
                    study.check(run(*args), expected)
                    zeros = run(torch.zeros_like(do), *args[1:])
                    self.assertTrue(all(torch.count_nonzero(t) == 0 for t in zeros))
                    with self.assertRaises(AssertionError):
                        study.check(zeros, expected)

    def test_dtype_bounds(self):
        for dtype, tol in ((torch.float16, .005), (torch.bfloat16, .016)):
            ref = tuple(torch.zeros((1 << 20) + 1, dtype=dtype) for _ in range(3))
            for j in range(3):
                actual = list(ref)
                actual[j] = ref[j].clone()
                actual[j][-1] = tol * 0.99
                study.check(actual, ref)
                actual[j][-1] = tol * 1.02
                with self.assertRaises(AssertionError):
                    study.check(actual, ref)
            with self.assertRaises(ValueError):
                study.check(ref[:2], ref)

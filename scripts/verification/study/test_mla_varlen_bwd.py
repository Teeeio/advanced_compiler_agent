import json
from itertools import accumulate
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import mla_varlen_bwd as study
else:
    import mla_varlen_bwd as study


class PackedMLABackwardTest(unittest.TestCase):
    def test_manifest_contract(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(path.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [x["name"] for x in cases])
        spec = root / "TileOPs/src/tileops/manifest/spec/attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        self.assertEqual(list(entry["signature"]["inputs"]),
                         ["do", "q", "k", "v", "o", "lse", "cu_seqlens_q", "cu_seqlens_kv"])
        self.assertEqual(list(entry["signature"]["outputs"]), ["dq", "dk", "dv"])
        for row in entry["workloads"]:
            for dt in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{dt['T']}"]
                self.assertEqual(cfg["shape"], [row["T_q"], row["H"], row["D_qk"]])
                self.assertEqual(cfg["other_shape"], [row["T_kv"], row["H"], row["D_v"]])
                self.assertEqual(cfg["dtype"], dt["T"])
                self.assertTrue(row["is_causal"])
                self.assertIsNone(row.get("sm_scale"))
                lengths = cfg["lengths"]
                self.assertEqual(row["q_lens"], row["kv_lens"])
                if isinstance(row["q_lens"], list):
                    self.assertEqual(lengths, row["q_lens"])
                else:
                    self.assertEqual(len(set(lengths)), 1)
                    self.assertEqual(row["q_lens"], f"repeat({lengths[0]}, {len(lengths)})")
                self.assertEqual(sum(lengths), row["T_q"])
                self.assertEqual(row["T_q"], row["T_kv"])
                self.assertTrue(cfg["large"])
                self.assertEqual(cfg["chunks"], row["H"] // 16 * sum((n + 1023) // 1024 for n in lengths))

    def test_saved_lse_gradients_and_boundaries(self):
        for lengths, h, seed, dtype in (([7, 1027, 9], 2, 75, "float16"), ([17, 35], 17, 193, "bfloat16")):
            total = sum(lengths)
            cfg = dict(shape=[total, h, 192], other_shape=[total, h, 128], dtype=dtype, lengths=lengths)
            with patch.dict(study.CASES, small=cfg):
                args, expected = study.inputs("small", seed)
                do, q, k, v, o, lse, cu_q, cu_kv = args
                gen = torch.Generator(device="cpu").manual_seed(seed)
                for t in (q, k, v, do):
                    self.assertTrue(torch.equal(t, torch.randn(t.shape, dtype=t.dtype, generator=gen)))
                for cu in (cu_q, cu_kv):
                    self.assertEqual(cu.dtype, torch.int32)
                    self.assertEqual(cu.tolist(), list(accumulate(lengths, initial=0)))
                self.assertEqual(lse.shape, (h, total))
                self.assertEqual(lse.dtype, torch.float32)
                first = cu_q[:-1].long()
                self.assertTrue(torch.equal(o[first], v[first]))
                peak = (q[first].float() * k[first].float()).sum(-1) * 192**-0.5
                torch.testing.assert_close(lse[:, first], peak.T, atol=1e-5, rtol=1e-5)
                for grad, t in zip(expected, (q, k, v), strict=True):
                    self.assertEqual(grad.shape, t.shape)
                    self.assertEqual(grad.dtype, t.dtype)
                for variant in study.variants("small"):
                    run = study.build("small", variant)
                    study.check(run(*args), expected)
                    with self.assertRaisesRegex(ValueError, "lse"):
                        run(*args[:5], lse.T.contiguous(), cu_q, cu_kv)
                    zeros = run(torch.zeros_like(do), *args[1:])
                    self.assertTrue(all(torch.count_nonzero(t) == 0 for t in zeros))
                    with self.assertRaises(AssertionError):
                        study.check(zeros, expected)

    def test_all_three_gradients_and_key_tail(self):
        for dtype, tol in ((torch.float16, 0.005), (torch.bfloat16, 0.016)):
            expected = tuple(torch.zeros(1, 2, d, dtype=dtype) for d in (192, 192, 128))
            for index in range(3):
                actual = [t.clone() for t in expected]
                actual[index][0, 1, -1] = tol * .99
                study.check(tuple(actual), expected)
                actual[index][0, 1, -1] = tol * 1.02
                with self.assertRaises(AssertionError):
                    study.check(tuple(actual), expected)

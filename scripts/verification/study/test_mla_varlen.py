import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import mla_varlen as study
else:
    import mla_varlen as study


class TestMLAVarlen(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [x["name"] for x in cases])
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        self.assertTrue(entry["signature"]["params"]["is_causal"]["default"])
        self.assertEqual(len(study.CASES), 4)
        for row in entry["workloads"]:
            self.assertEqual(row["DN"], row["DV"])
            self.assertTrue(row.get("is_causal", True))
            self.assertIsNone(row.get("sm_scale"))
            for dt in row["dtype_cases"]:
                cfg = study.CASES[f"{row['label']}-{dt['T']}"]
                self.assertEqual(cfg["shape"], [row["T_q"], row["H"], row["DN"] + row["PE"]])
                self.assertEqual(cfg["other_shape"], [row["T_q"], row["H"], row["DV"]])
                self.assertEqual(cfg["dtype"], dt["T"])
                lens = cfg["lengths"]
                self.assertEqual(cfg["chunks"], len(lens))
                self.assertEqual(row["seq_lens"], lens if len(set(lens)) > 1 else f"repeat({lens[0]}, {len(lens)})")

    def fused_cpu(self, q, k, v, heads, layout, *, scale, atten_mask, sparse_mode, keep_prob, inner_precise):
        # 只模拟融合接口的布局、压缩掩码和统计量语义，无法验证设备支持或精度。
        self.assertEqual((sparse_mode, keep_prob, inner_precise), (2, 1.0, 0))
        self.assertEqual(atten_mask.shape, (2048, 2048))
        self.assertEqual(q.shape, k.shape)
        self.assertEqual(k.shape, v.shape)
        self.assertEqual(torch.count_nonzero(v[..., 128:]), 0)
        if layout == "BSND":
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        self.assertEqual(q.shape[1], heads)
        n = q.shape[2]
        score = ((q.float() @ k.float().transpose(-2, -1)) * scale).masked_fill(atten_mask[:n, :n], -torch.inf)
        peak = score.amax(-1, keepdim=True)
        exp = (score - peak).exp()
        mass = exp.sum(-1, keepdim=True)
        out = ((exp @ v.float()) / mass).to(q.dtype)
        return (out if layout == "BNSD" else out.transpose(1, 2),
                peak.expand(-1, -1, -1, 8), mass.expand(-1, -1, -1, 8))

    def test_offsets_and_lse(self):
        for dtype, seed in (("bfloat16", 75), ("float16", 193)):
            cfg = dict(shape=[21, 10, 192], other_shape=[21, 10, 128], lengths=[3, 13, 5], dtype=dtype)
            with patch.dict(study.CASES, small=cfg), patch.dict(
                sys.modules, torch_npu=SimpleNamespace(npu_fusion_attention=self.fused_cpu)
            ):
                args, expected = study.inputs("small", seed)
                self.assertEqual(args[-1].tolist(), [0, 3, 16, 21])
                self.assertEqual(expected[1].dtype, torch.float32)
                for name in study.variants("small"):
                    out = study.build("small", name)(*args)
                    study.check(out, expected)
                    self.assertTrue(torch.equal(out[0][[0, 3, 16]], args[3][[0, 3, 16]]))

    def test_bound_per_output(self):
        for dtype, delta in ((torch.float16, 0.0041), (torch.bfloat16, 0.021)):
            out, lse = torch.zeros(4, dtype=dtype), torch.zeros(4)
            for invalid in ((out + delta, lse), (out, lse + 0.0021), (out,)):
                with self.assertRaises((AssertionError, ValueError)):
                    study.check(invalid, (out, lse))

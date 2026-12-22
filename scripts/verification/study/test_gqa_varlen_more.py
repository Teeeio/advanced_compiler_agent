import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import gqa_varlen, gqa_varlen_more as study
else:
    import gqa_varlen
    import gqa_varlen_more as study


class MoreVarlen(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        op = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        ledger = root / "scripts/verification/ledger/data/base.json"
        rows = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        names = [r["name"] for r in rows if "float8" not in r["name"] and r["name"] not in gqa_varlen.CASES]
        self.assertEqual(len(study.CASES), 20)
        self.assertEqual(list(study.CASES), names)
        for row in op["workloads"]:
            for dtype in row["dtype_cases"]:
                case = f'{row["label"]}-{dtype["T"]}'
                if case not in study.CASES:
                    continue
                cfg = study.CASES[case]
                self.assertEqual(cfg["shape"], [row["T_q"], row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["T_kv"], row["H_kv"], row["D"]])
                self.assertEqual(cfg["dtype"], dtype["T"])
                self.assertTrue(row.get("is_causal", op["signature"]["params"]["is_causal"]["default"]))
                self.assertEqual(cfg["window"], row.get("window_size_left", -1))
                self.assertEqual(cfg["sinks"], "sinks" in row.get("some", []))
                rope = row.get("pos_encoding_mode") == "rope"
                self.assertEqual(cfg["rotary_dim"], row.get("rotary_dim", row["D"]) if rope else 0)
                self.assertEqual(cfg["layout"], row.get("rope_layout", "neox") if rope else None)
                for key in ("q", "kv"):
                    lengths = cfg[key + "_lengths"]
                    self.assertEqual(row[key + "_lens"], lengths if len(set(lengths)) > 1
                                     else f"repeat({lengths[0]}, {len(lengths)})")

    def test_partial_and_interleaved(self):
        for case, seed in (("llama-8b-rope-partial-float16", 75), ("gpt-oss-rope-interleaved-bfloat16", 193)):
            args, expected = study.inputs(case, seed)
            for name in study.variants(case):
                study.check(study.build(case, name)(*args), expected)
        x = torch.tensor([[[1., 2., 3., 4., 5., 6.]]])
        pos = torch.tensor([0])
        for layout, want in (("neox", [-3, -4, 1, 2, 5, 6]), ("interleaved", [-2, 1, -4, 3, 5, 6])):
            got = study._rotate(x, pos, torch.zeros(1, 2), torch.ones(1, 2), layout)
            self.assertEqual(got.flatten().tolist(), want)

    def test_window_and_sink(self):
        case = "gpt-oss-sink-mixed-float16"
        args, expected = study.inputs(case, 193)
        for name in study.variants(case):
            run = study.build(case, name)
            study.check(run(*args), expected)
            q, k, v, cu_q, cu_k, sinks = args
            # 零分数、V 为 1、sink 分数为 0。第 2 段单查询右对齐，含窗口左边界。
            got = run(torch.zeros_like(q), k, torch.ones_like(v), cu_q, cu_k, torch.zeros_like(sinks))
            values = torch.tensor([.5, 129 / 130, .5, 17 / 18], dtype=q.dtype)
            torch.testing.assert_close(got[[0, 1024, 1025, -1], 0, 0], values, atol=0, rtol=0)

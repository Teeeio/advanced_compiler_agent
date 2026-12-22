import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_kimi_shared_xl as study, moe_shared_large
else:
    import moe_kimi_shared_xl as study
    import moe_shared_large


class KimiSharedXLTest(unittest.TestCase):
    def test_contract_and_projection_size(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases if c["name"].startswith("kimi-k2-")])
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        self.assertEqual(list(entry["signature"]["inputs"]),
                         ["hidden_states", "gating_output", "w_gate_up", "w_down", "correction_bias",
                          "shared_w_gate_up", "shared_w_down"])
        self.assertEqual(list(entry["signature"]["outputs"]), ["shared_output", "routed_output"])
        rows = [r for r in entry["workloads"] if r["label"].startswith("kimi-k2-")]
        self.assertEqual(len(rows), 7)
        for row in rows:
            cfg = study.CASES[row["label"] + "-bfloat16"]
            self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
            self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
            self.assertEqual(cfg["shared"], row["S"])
            self.assertEqual(cfg["k"], row["top_k"])
            self.assertEqual(cfg["scale"], row["routed_scaling_factor"])
            self.assertEqual(cfg["groups"], row.get("num_expert_group", 1))
            self.assertEqual(cfg["keep"], row.get("topk_group", 1))
            self.assertEqual(row["scoring_func"], "sigmoid")
            self.assertTrue(row["renormalize"])
            self.assertEqual(row["dtype_cases"], [{"D": cfg["dtype"]}])
            self.assertEqual(row["some"], ["correction_bias", "shared_w_gate_up"])
            self.assertTrue(cfg["large"])
            e, width, h = cfg["shape"]
            self.assertEqual(e * width * h * 2, 21 << 30)
            self.assertEqual(2 * e % cfg["chunks"], 0)
            self.assertEqual(2 * e // cfg["chunks"] * width * h * 4, 1792 << 20)

    def test_complete_routes_and_both_outputs(self):
        # 保留 384 个专家和每行 8 条路由。T=1 和 4096 需要补齐，T=32 有近同分行。
        for t, seed in ((1, 75), (32, 193), (4096, 75)):
            case = f"kimi-k2-t{t}-bfloat16"
            cfg = dict(study.CASES[case], shape=[384, 64, 64], other_shape=[t, 64], shared=192)
            with self.subTest(case=case), patch.dict(study.CASES, small=cfg), patch.dict(moe_shared_large.CASES, small=cfg):
                args, expected = study.inputs("small", seed)
                # 旧单组参考一次性生成全部随机值，并独立枚举近同分路由。
                original, ref = moe_shared_large.inputs("small", seed)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, original, strict=True)))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, ref, strict=True)))
                for variant in study.variants("small"):
                    run = study.build("small", variant)
                    out = run(*args)
                    self.assertEqual(tuple(x.shape for x in out), ((t, 64), (t, 64)))
                    study.check(out, expected)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, original, strict=True)))
                alternative = ref[1].clone()
                for row, choices in ref[1].alternatives.items():
                    alternative[row] = choices[-1]
                study.check((ref[0], alternative), expected)
                with self.assertRaises(AssertionError):
                    study.check((torch.zeros_like(ref[0]), ref[1]), expected)
                with self.assertRaises(AssertionError):
                    study.check((ref[0], torch.zeros_like(ref[1])), expected)
                x, logits, gu, down, bias, sg, sd = args
                with self.assertRaises(AssertionError):
                    study.check(run(x, logits, gu, down, -bias, sg, sd), expected)

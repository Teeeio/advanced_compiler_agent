"""核对 MoE 规格与原始路由。缩小 H 和 F，保留所有 token、专家和选中路由。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_expert_more as expert, moe_fused_experts_more as routed, moe_fused_more as fused
else:
    import moe_expert_more as expert
    import moe_fused_experts_more as routed
    import moe_fused_more as fused


class MoreExperts(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        ops = yaml.safe_load(spec.read_text("utf8"))
        for mod, count in ((expert, 6), (routed, 6), (fused, 7)):
            rows = {s["label"]: s for s in ops[mod.OP]["workloads"]}
            self.assertEqual(len(mod.CASES), count)
            self.assertEqual(list(mod.CASES), [c["name"] for c in ledger[mod.OP]["cases"] if c["name"] in mod.CASES])
            for case, cfg in mod.CASES.items():
                label, suffix = case.rsplit("-", 1)
                row = rows[label]
                self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                self.assertEqual(cfg["other_shape"], [row.get("T", row.get("P")), row["H"]])
                self.assertEqual(cfg["dtype"], {"fp16": "float16", "bf16": "bfloat16"}.get(suffix, suffix))
                self.assertIn({"D": cfg["dtype"]}, row["dtype_cases"])
                self.assertEqual(row.get("activation", "silu_and_mul"), "swigluoai" if cfg["bias"] else "silu_and_mul")
                self.assertEqual(row.get("some", []), ["b_gate_up", "b_down"] if cfg["bias"] else [])
                if mod is expert:
                    self.assertEqual(row["layout"]["contiguous"],
                                     dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                    self.assertEqual(row["P"] % row["E"], 0)
                else:
                    self.assertEqual(cfg["k"], row.get("K", row.get("top_k")))
                    self.assertEqual(row["T"] * cfg["k"] % row["E"], 0)
                    if mod is fused:
                        self.assertEqual(row.get("scoring_func", "softmax"), "softmax")
                        self.assertTrue(row["renormalize"])
                        self.assertEqual(row.get("num_expert_group", 1), 1)

    def test_reduced_width(self):
        for mod, case in ((expert, "qwen3-235b-decode-fp16"), (expert, "gpt-oss-120b-decode-bf16"),
                          (routed, "qwen3-235b-decode-bfloat16"), (routed, "gpt-oss-120b-decode-bfloat16"),
                          (fused, "qwen3-235b-prefill-bfloat16"), (fused, "gpt-oss-120b-prefill-bfloat16")):
            cfg = mod.CASES[case]
            with self.subTest(case=case), patch.dict(cfg, shape=[cfg["shape"][0], 64, 128],
                                                       other_shape=[cfg["other_shape"][0], 128]):
                for seed in (75, 193):
                    args, expected = mod.inputs(case, seed)
                    saved = tuple(x.clone() for x in args)
                    for name in mod.variants(case):
                        run = mod.build(case, name)
                        mod.check(run(*args), expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                    if mod is fused:
                        other = expected.clone()
                        for row, options in expected.alternatives.items():
                            other[row] = options[-1]
                        mod.check(other, expected)
                        with self.assertRaises(AssertionError):
                            mod.check(run(args[0], -args[1], *args[2:]), expected)
                    if mod is not expert:
                        bad = list(args)
                        i = 2 if mod is fused else 1
                        bad[i] = torch.cat(bad[i].chunk(2, 1)[::-1], 1)
                        with self.assertRaises(AssertionError):
                            mod.check(run(*bad), expected)

    def test_boundary_routes(self):
        # 第 3 个专家距第 2 名不到一倍容差，第 4 个在两倍筛选范围内但不合规。
        scores = torch.tensor([[.4, .2, .199998, .199995], [.4, .3, .2, .1]])
        choices = dict(fused.admissible(scores, scores.topk(2, sorted=False).indices))
        self.assertEqual(list(choices), [0])
        self.assertEqual({tuple(ids.sort().values.tolist()) for ids in choices[0]}, {(0, 1), (0, 2)})
        expected = torch.tensor([[1., 0.]])
        expected.alternatives = {0: [expected[0], torch.tensor([0., 1.])]}
        fused.check(torch.tensor([[0., 1.]]), expected)
        with self.assertRaises(AssertionError):
            fused.check(torch.tensor([[1., 1.]]), expected)

"""核对 GPT-OSS 的专家 MLP、融合专家，以及 Qwen3 的单 token 融合 MoE。"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_expert, moe_fused, moe_fused_experts
else:
    import moe_expert, moe_fused, moe_fused_experts


class ExpertTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = root / "scripts/verification/ledger/data"
        base = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        extra = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        for mod in (moe_expert, moe_fused_experts, moe_fused):
            case, cfg = next(iter(mod.CASES.items()))
            self.assertIn(case, [row["name"] for row in (base | extra)[mod.OP]["cases"]])
            row = next(s for s in data[mod.OP]["workloads"] if s["label"] == case.rsplit("-", 1)[0])
            self.assertEqual(cfg["shape"], [row["E"], 2*row["F"], row["H"]])
            self.assertEqual(cfg["other_shape"], [row.get("T", row.get("P")), row["H"]])
            self.assertEqual(row["dtype_cases"], [{"D": cfg["dtype"]}])
            self.assertEqual(cfg["chunks"], 4 if mod is moe_fused_experts else 1)
            if mod is moe_fused:
                self.assertEqual(cfg["k"], row["top_k"])
                self.assertTrue(row["renormalize"])
                params = data[mod.OP]["signature"]["params"]
                self.assertEqual(params["scoring_func"]["default"], "softmax")
                self.assertEqual(params["activation"]["default"], "silu_and_mul")
            else:
                self.assertEqual(row["activation"], "swigluoai")
                self.assertEqual(row["some"], ["b_gate_up", "b_down"])
                if mod is moe_expert:
                    self.assertEqual(row["layout"]["contiguous"],
                                     dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                else:
                    self.assertEqual(cfg["k"], row["K"])

    def test_reduced_width(self):
        for mod in (moe_expert, moe_fused_experts, moe_fused):
            case, cfg = next(iter(mod.CASES.items()))
            e, t = cfg["shape"][0], cfg["other_shape"][0]
            with self.subTest(case=case), patch.dict(cfg, shape=[e, 32, 32], other_shape=[t, 32]):
                for seed in (75, 193):
                    args, ref = mod.inputs(case, seed)
                    if seed == 75:
                        original = args
                    else:
                        self.assertFalse(torch.equal(original[0], args[0]))
                        if mod is moe_fused:
                            self.assertTrue(torch.equal(original[1], args[1]))
                    saved = tuple(x.clone() for x in args)
                    for variant in mod.variants(case):
                        fn = mod.build(case, variant)
                        mod.check(fn(*args), ref)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, saved)))
                        changed = list(args)
                        if mod is moe_fused:
                            changed[1] = -args[1]
                        else:
                            changed[-1] = torch.zeros_like(args[-1])
                        with self.assertRaises(AssertionError):
                            mod.check(fn(*changed), ref)

    def test_concentrated_routes(self):
        # 相同四个专家接收全部 token，跨过多个块。其余专家为空。
        mod = moe_fused_experts
        case, cfg = next(iter(mod.CASES.items()))
        with patch.dict(cfg, shape=[32, 32, 32], other_shape=[128, 32]):
            (x, gu, down, weights, ids, bg, bd), _ = mod.inputs(case, 75)
            ids[:] = torch.tensor([31, 6, 8, 0], dtype=torch.int32)
            ref = torch.zeros_like(x, dtype=torch.float32)
            for rank, i in enumerate(ids[0].tolist()):
                y = x.float() @ gu[i].float().T + bg[i].float()
                z = mod.activate(y) @ down[i].float().T + bd[i].float()
                ref += z * weights[:, rank, None]
            for variant in mod.variants(case):
                got = mod.build(case, variant)(x, gu, down, weights, ids, bg, bd)
                mod.check(got, ref.bfloat16())

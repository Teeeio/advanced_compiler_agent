"""MoE 路由与共享专家的台账、完整路由规格及小规模门控测试。"""
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import moe_shared, moe_topk
else:
    import moe_shared, moe_topk


class MoETopKSharedTest(unittest.TestCase):
    def test_spec_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = root / "scripts/verification/ledger/data"
        base = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        extra = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        for mod in (moe_topk, moe_shared):
            cases = (base | extra)[mod.OP]["cases"]
            self.assertEqual(list(mod.CASES), [r["name"] for r in cases])
        for row in data[moe_topk.OP]["workloads"]:
            self.assertTrue(row["renormalize"])
            for dtype in row["dtype_cases"]:
                cfg = moe_topk.CASES[row["label"] + "-" + dtype["G"]]
                self.assertEqual(cfg, dict(shape=[row["T"], row["E"]], dtype=dtype["G"], k=row["top_k"],
                                           scoring=row["scoring_func"], bias="correction_bias" in row.get("some", []),
                                           groups=row.get("num_expert_group", 1), keep=row.get("topk_group", 1),
                                           scale=row.get("routed_scaling_factor", 1), backend="torch"))
        for row in data[moe_shared.OP]["workloads"]:
            t, h, s = row["T"], row["H"], row["S"]
            for dtype in row["dtype_cases"]:
                cfg = moe_shared.CASES[f"{t}x{h}x{s}-{dtype['D']}"]
                self.assertEqual(cfg, dict(shape=[t, h, s], dtype=dtype["D"], backend="torch", large=s == 18432))

    def test_route_dual_seed(self):
        for case, cfg in moe_topk.CASES.items():
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed):
                    args, expected = moe_topk.inputs(case, seed)
                    saved = tuple(x.clone() for x in args)
                    for variant in moe_topk.variants(case):
                        out = moe_topk.build(case, variant)(*args)
                        moe_topk.check(out, expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                        weights, ids = out
                        self.assertTrue(torch.allclose(weights.sum(1), torch.full((len(ids),), cfg["scale"])))
                    # 任意返回顺序可以接受，同一专家重复和错用偏置权重拒绝。
                    moe_topk.check((weights.flip(1), ids.flip(1)), expected)
                    with self.assertRaises(AssertionError):
                        moe_topk.check((weights, ids[:, :1].expand_as(ids)), expected)
                    with self.assertRaises(AssertionError):
                        moe_topk.check((weights * 1.01, ids), expected)

    def test_shared_reduced_shape_both_paths(self):
        # 只验证逻辑，两条真实尺寸的 Kimi 路径留给大内存实例。
        gen = torch.Generator(device="cpu").manual_seed(75)
        for case, cfg in moe_shared.CASES.items():
            x, weights, down = (torch.randn(shape, generator=gen).to(getattr(torch, cfg["dtype"]))
                                for shape in ((5, 16), (64, 16), (16, 32)))
            gate, up = (x.float() @ weights.float().T).chunk(2, dim=1)
            expected = ((torch.nn.functional.silu(gate) * up) @ down.float().T).to(x.dtype)
            for variant in moe_shared.variants(case):
                run = moe_shared.build(case, variant)
                moe_shared.check(run(x, weights, down), expected)
                with self.assertRaises(AssertionError):
                    moe_shared.check(run(x, weights.roll(32, 0), down), expected)
        # 逐元素误差小于 1e-2，但相对总能量误差超限。
        with self.assertRaises(AssertionError):
            moe_shared.check(torch.full((2,), .001), torch.zeros(2))

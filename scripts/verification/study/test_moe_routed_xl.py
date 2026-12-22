"""完整 token、专家和分组数下的路由测试。仅缩小 H、F 和 S。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_routed_xl as fused, moe_routed_shared_xl as shared
else:
    import moe_routed_xl as fused
    import moe_routed_shared_xl as shared


class RoutedXL(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        ops = yaml.safe_load(spec.read_text("utf8"))
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        for mod, count in ((fused, 4), (shared, 8)):
            rows = {row["label"]: row for row in ops[mod.OP]["workloads"]}
            names = [c["name"] for c in ledger[mod.OP]["cases"] if c["name"] in mod.CASES]
            self.assertEqual(len(mod.CASES), count)
            self.assertEqual(list(mod.CASES), names)
            for case, cfg in mod.CASES.items():
                label, dtype = case.rsplit("-", 1)
                row = rows[label]
                self.assertIn({"D": dtype}, row["dtype_cases"])
                self.assertEqual(cfg["dtype"], dtype)
                self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
                self.assertEqual(cfg["shared"], row.get("S", 0))
                self.assertEqual(cfg["groups"], row.get("num_expert_group", 1))
                self.assertEqual(cfg["keep"], row.get("topk_group", 1))
                self.assertEqual(cfg["k"], row["top_k"])
                self.assertEqual(cfg["scale"], row["routed_scaling_factor"])
                self.assertEqual(row["scoring_func"], "sigmoid")
                self.assertTrue(row["renormalize"])
                self.assertIn("correction_bias", row["some"])
                self.assertEqual("shared_w_gate_up" in row["some"], mod is shared)
                self.assertEqual(row.get("tp_size", 1), 1)
                self.assertEqual(row.get("activation", "silu_and_mul"), "silu_and_mul")
                e, n, h = cfg["shape"]
                self.assertEqual(e % cfg["k"], 0)
                self.assertLess(2 * e * n * h * 4 // cfg["chunks"], 2 * 1024**3)

    def test_group_and_expert_boundaries(self):
        # 每组前三列。组 0 与组 1 的前两名分数和相等，按低编号先选 0。
        # 第 0 组内部亦有二选一。第 2 组虽然有单个高分，组总分仍不足。
        scores = torch.tensor([[.8, .4, .4, .7, .5, .2, .9, .1, .05]])
        ids, near = fused.cpu_routes(scores, dict(k=2, groups=3, keep=1))
        self.assertIn(set(ids[0].tolist()), ({0, 1}, {0, 2}))
        self.assertEqual({tuple(idx.sort().values.tolist()) for idx in near[0]}, {(0, 1), (0, 2), (3, 4)})

    def test_both_workload_classes(self):
        for mod, case in ((fused, "ds-v3-grouped-prefill-bfloat16"), (fused, "kimi-k2-decode-bfloat16"),
                          (shared, "ds-v3-grouped-t1-bfloat16"), (shared, "ds-v3-grouped-t32-float16")):
            cfg = mod.CASES[case]
            t = cfg["other_shape"][0]
            with self.subTest(case=case), patch.dict(cfg, shape=[256, 64, 128], other_shape=[t, 128],
                                                       shared=64 if mod is shared else 0):
                for seed in (75, 193):
                    args, ref = mod.inputs(case, seed)
                    if seed == 75:
                        original = args
                    else:
                        self.assertTrue(torch.equal(original[1], args[1]))
                        self.assertTrue(torch.equal(original[4], args[4]))
                        self.assertFalse(torch.equal(original[0], args[0]))
                    for name in mod.variants(case):
                        run = mod.build(case, name)
                        mod.check(run(*args), ref)
                    # 修改偏置会改变真实选择。共享输出本身不足以使错误路由通过。
                    bad = list(args)
                    bad[4] = -bad[4]
                    with self.assertRaises(AssertionError):
                        mod.check(run(*bad), ref)
                    if mod is shared:
                        with self.assertRaises(AssertionError):
                            mod.check((torch.zeros_like(ref[0]), ref[1]), ref)
                    else:
                        other = ref.clone()
                        for row, refs in ref.alternatives.items():
                            other[row] = refs[-1]
                        mod.check(other, ref)

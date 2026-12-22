"""DS-v3 两组大专家的清单、分块随机流、路由和原地输出验证。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_expert_xl as expert, moe_fused_experts_xl as routed
else:
    import moe_expert_xl as expert
    import moe_fused_experts_xl as routed


ROOT = Path(__file__).resolve().parents[3]


class XLExperts(unittest.TestCase):
    def test_manifest_and_ledger(self):
        data = ROOT / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_bytes())["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_bytes()))
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        manifest = yaml.safe_load(spec.read_text("utf-8"))
        for mod in (expert, routed):
            entry = manifest[mod.OP]
            rows = {r["label"]: r for r in entry["workloads"]}
            names = [r["name"] for r in ledger[mod.OP]["cases"] if r["name"].startswith("ds-v3-")]
            self.assertEqual(list(mod.CASES), names)
            self.assertEqual(len(names), 4)
            for case, cfg in mod.CASES.items():
                label, suffix = case.rsplit("-", 1)
                row = rows[label]
                self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                self.assertEqual(cfg["other_shape"], [row.get("P", row.get("T")), row["H"]])
                self.assertIn({"D": cfg["dtype"]}, row["dtype_cases"])
                self.assertEqual(cfg["dtype"], {"fp16": "float16", "bf16": "bfloat16"}.get(suffix, suffix))
                self.assertEqual(row.get("activation", "silu_and_mul"), "silu_and_mul")
                self.assertFalse(row.get("some"))
                self.assertEqual(row["E"] * 3 * row["F"] * row["H"] * 2, 21 * 1024**3)
                if mod is expert:
                    self.assertEqual(row["layout"]["contiguous"],
                                     dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                    self.assertEqual(row["P"] % row["E"], 0)
                else:
                    self.assertEqual(row["K"], cfg["k"])
                    self.assertEqual(row["T"] * row["K"] % row["E"], 0)
                    self.assertEqual(row.get("routed_scaling_factor", 1.), 1.)
                    inputs = entry["signature"]["inputs"]
                    self.assertEqual(list(inputs)[mod.OUT_INDEX], "output")
                    self.assertTrue(inputs["output"]["mutated"] and inputs["output"]["write_only"])

    def test_stream_matches_unsplit_weights(self):
        # 一个完整专家的门控矩阵已跨过 2^24 边界，尾段之后继续生成下投影和路由权重。
        for seed, dtype in ((75, torch.float16), (193, torch.bfloat16)):
            gen = torch.Generator().manual_seed(seed)
            base = torch.Generator().manual_seed(seed)
            for shape in ((1, 4096, 7168), (1, 7168, 2048)):
                actual = expert.sample(shape, dtype, gen, .02)
                original = torch.randn(shape, generator=base).to(dtype).mul_(.02)
                self.assertTrue(torch.equal(actual, original))
                del actual, original
            self.assertTrue(torch.equal(gen.get_state(), base.get_state()))
            self.assertTrue(torch.equal(torch.randn(512, 8, generator=gen), torch.randn(512, 8, generator=base)))

    def test_physical_prefix_and_rounding(self):
        case = "ds-v3-decode-fp16"
        cfg = expert.CASES[case]
        with patch.dict(cfg, shape=[256, 64, 128], other_shape=[4096, 128]):
            args, expected = expert.inputs(case, 75)
            self.assertEqual(args[3].tolist(), list(range(16, 4097, 16)))
            for variant in expert.variants(case):
                run = expert.build(case, variant)
                result = run(*args)
                expert.check(result, expected)
                self.assertFalse(torch.equal(result, run(*args[:3], args[3].roll(1))))
                with self.assertRaises(AssertionError):
                    expert.check(result + 1, expected)

    def test_skewed_routes_and_write_only_output(self):
        case = "ds-v3-decode-bfloat16"
        cfg = routed.CASES[case]
        with patch.dict(cfg, shape=[256, 64, 128], other_shape=[512, 128]):
            args, _ = routed.inputs(case, 193)
            output, x, gu, down, weights, ids = args
            # 全部 token 只走相同 8 个专家，覆盖多块专家和空专家。
            ids.copy_(torch.arange(8, dtype=torch.int32))
            target = routed.routed.reference(x, gu, down, weights, ids, ())
            saved = [t.clone() for t in args[1:]]
            for variant in routed.variants(case):
                run = routed.build(case, variant)
                output.fill_(torch.nan)
                self.assertIs(run(*args), output)
                routed.check(output, target)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(saved, args[1:], strict=True)))
                # 上层路由若还要乘缩放系数，必须能接收未舍入的 FP32 结果。
                fp32 = torch.empty_like(output, dtype=torch.float32)
                routed.projection(variant, cfg["chunks"])(fp32, *args[1:])
                self.assertTrue(torch.equal(fp32.to(x.dtype), output))
                self.assertFalse(torch.equal(fp32, output.float()))
                swapped = torch.cat(gu.chunk(2, 1)[::-1], 1)
                with self.assertRaises(AssertionError):
                    routed.check(run(output, x, swapped, down, weights, ids), target)


def replay():
    """只缩 H、F，保留原始专家数、行数、路由和精度，直接对照上游输入、参考及负例。"""
    import sys
    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.moe import MoEExpertMLPWorkload, MoEExpertsWorkload

    torch.set_num_threads(min(4, torch.get_num_threads()))
    for mod, cls in ((expert, MoEExpertMLPWorkload), (routed, MoEExpertsWorkload)):
        entry = load_manifest()[mod.OP]
        plan = entry_plan(mod.OP, entry, load_adts(), resolve=False)
        rows = {r["label"]: r for r in entry["workloads"]}
        for case, cfg in mod.CASES.items():
            row = dict(rows[case.rsplit("-", 1)[0]], H=128, F=32)
            ref = cls(instantiate(plan, row, {"D": cfg["dtype"]}), device="cpu")
            with patch.dict(cfg, shape=[256, 64, 128], other_shape=[cfg["other_shape"][0], 128]):
                for seed in (75, 193):
                    args, expected = mod.inputs(case, seed)
                    torch.manual_seed(seed)
                    full = ref.gen_inputs()
                    source = tuple(t for t in full if t is not None)
                    assert all(torch.equal(a, b) for a, b in zip(args, source, strict=True))
                    target = ref.ref_program(*full)
                    assert torch.equal(expected, target)
                    rule = ref.verification(*full)
                    for variant in mod.variants(case):
                        y = mod.build(case, variant)(*args)
                        if mod is routed:
                            assert y is args[0]
                        mod.check(y, target)
                        rule.validator(y, target)
                    for control in rule.controls:
                        bad = control.run(ref.ref_program, full)
                        with unittest.TestCase().assertRaises(AssertionError):
                            mod.check(bad, expected)
                    print(case, seed, "matched", flush=True)


if __name__ == "__main__":
    replay()

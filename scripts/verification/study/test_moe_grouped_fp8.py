"""MoEGroupedGemmFP8FwdOp 的分块尺度、原始随机序列和有效行验收。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_grouped_fp8 as moe
else:
    import moe_grouped_fp8 as moe


ROOT = Path(__file__).resolve().parents[3]


class TestGroupedFP8(unittest.TestCase):
    def test_manifest_and_ledger(self):
        ledger = ROOT / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_bytes())[moe.OP]["cases"]
        self.assertCountEqual(moe.CASES, [row["name"] for row in cases])
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        rows = yaml.safe_load(spec.read_text("utf-8"))[moe.OP]["workloads"]
        self.assertCountEqual(moe.CASES, [row["label"] for row in rows])
        for row in rows:
            cfg = moe.CASES[row["label"]]
            e, n, k, m = row["E"], row["N"], row["K"], row["layout"]["masked"]["max_m"]
            self.assertEqual(cfg["shape"], [e, n, k])
            self.assertEqual(cfg["other_shape"], [e, m, k])
            self.assertEqual(cfg["tokens"], row["T"])
            self.assertEqual(cfg["dtype"], "float8_e4m3fn")
            sizes = moe._counts(e, row["T"])
            self.assertEqual(sum(sizes), row["T"])
            self.assertLessEqual(max(sizes), m)
        self.assertEqual(moe._counts(8, 768), [128, 64] * 4)
        self.assertEqual(moe._counts(48, 64).count(0), 13)

    def test_two_seeds_masks_and_scales(self):
        case = "kimi-k2-dec-b64-up"
        with patch.dict(moe.CASES[case], shape=[8, 256, 384], other_shape=[8, 8, 384], tokens=8):
            first, _ = moe.inputs(case, 75)
            args, expected = moe.inputs(case, 193)
            a, a_scale, b, b_scale, meta = args
            self.assertEqual([x.dtype for x in args],
                             [torch.float8_e4m3fn, torch.float32] * 2 + [torch.int32])
            self.assertEqual([x.shape for x in args], [(8, 8, 384), (8, 8, 3), (8, 256, 384),
                                                       (8, 2, 3), (8,)])
            self.assertEqual([torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                              for x, y in zip(first, args)], [False] * 4 + [True])
            saved = [x.view(torch.uint8).clone() for x in args]
            self.assertTrue((meta == 0).any())
            self.assertEqual(expected.dtype, torch.bfloat16)
            self.assertEqual(expected.atol, .02)
            for variant in moe.variants(case):
                fn = moe.build(case, variant)
                out = fn(*args)
                moe.check(out, expected)
                self.assertTrue(all(torch.equal(x.view(torch.uint8), y) for x, y in zip(args, saved)))
                self.assertFalse(out[~expected.valid_rows].count_nonzero())
                out[~expected.valid_rows] = float("nan")
                moe.check(out, expected)
                out[0, 0, 0] += 4
                with self.assertRaises(AssertionError):
                    moe.check(out, expected)
                for bad in ((torch.zeros_like(a), a_scale, b, b_scale, meta),
                            (a, a_scale.flip(-1), b, b_scale, meta),
                            (a, a_scale, b, b_scale.flip(1), meta),
                            (a, a_scale, b, b_scale, torch.zeros_like(meta))):
                    with self.assertRaises(AssertionError):
                        moe.check(fn(*bad), expected)


def replay():
    """全部路由对照原清单，再用最小完整规格跨过 2^24 分块边界回放原始生成和验收。"""
    import sys
    tree = ROOT / "TileOPs-ascend950"
    sys.path[:0] = [str(tree / "src"), str(tree)]
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest.workload import entry_plan, instantiate
    from workloads.moe import MoEGroupedGemmFP8Workload

    entry = load_manifest()[moe.OP]
    plan = entry_plan(moe.OP, entry, load_adts(), resolve=False)
    case = "qwen3-235b-dec-b64-down"
    for row in entry["workloads"]:
        call = instantiate(plan, row, {})
        assert moe._counts(row["E"], row["T"]) == call.metadata_values("layout_metadata")
        if row["label"] == case:
            ref = MoEGroupedGemmFP8Workload(call, device="cpu")
    for seed in (75, 193):
        args, expected = moe.inputs(case, seed)
        torch.manual_seed(seed)
        original = ref.gen_inputs()
        assert all(torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                   for x, y in zip(args, original, strict=True))
        target = ref.ref_program(*original)
        assert torch.equal(expected, target)
        rule = ref.verification(*original)
        for variant in moe.variants(case):
            out = moe.build(case, variant)(*args)
            moe.check(out, expected)
            rule.validator(out, target)
        print(case, seed, "matched inputs, output and both validators")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 2 and sys.argv[1] == "replay":
        replay()
    else:
        unittest.main()

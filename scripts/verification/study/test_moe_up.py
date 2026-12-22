"""DS 上投影和无共享权重的 Qwen 路由。保留行数、专家数及原始调度形状。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_grouped_up as grouped, moe_shared_qwen as qwen, moe_up_recheck
else:
    import moe_grouped_up as grouped
    import moe_shared_qwen as qwen
    import moe_up_recheck


class MoEUp(unittest.TestCase):
    def test_recheck_original_three_up_projections_only(self):
        self.assertEqual(set(moe_up_recheck.CASES), {
            "ds-v3-decode-mlp-up-bfloat16", "ds-v3-decode-mlp-up-float16", "ds-v3-prefill-mlp-up-bfloat16",
        })
        for case, cfg in moe_up_recheck.CASES.items():
            self.assertIs(cfg, grouped.CASES[case])
        for name in ("inputs", "check", "variants", "build"):
            self.assertIs(getattr(moe_up_recheck, name), getattr(grouped, name))

    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        ops = yaml.safe_load(spec.read_text("utf8"))
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        for mod, count in ((grouped, 5), (qwen, 1)):
            rows = {r["label"]: r for r in ops[mod.OP]["workloads"]}
            self.assertEqual(len(mod.CASES), count)
            self.assertEqual(list(mod.CASES), [c["name"] for c in ledger[mod.OP]["cases"] if c["name"] in mod.CASES])
            for case, cfg in mod.CASES.items():
                label, dtype = case.rsplit("-", 1)
                row = rows[label]
                self.assertIn({"D": dtype}, row["dtype_cases"])
                self.assertEqual(cfg["dtype"], dtype)
                self.assertFalse(row.get("some"))
                if mod is grouped:
                    self.assertEqual(cfg["activation"], row.get("activation"))
                    n = 2 * row["N"] if row.get("activation") else row["N"]
                    self.assertEqual(cfg["shape"], [row["E"], n, row["K"]])
                    self.assertEqual(cfg["other_shape"], [row["P"], row["K"]])
                    self.assertEqual(row["layout"]["contiguous"],
                                     dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                    self.assertEqual(row["P"] % row["E"], 0)
                    self.assertIsNone(row.get("out_dtype"))
                else:
                    self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                    self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
                    self.assertEqual(cfg["k"], row["top_k"])
                    self.assertEqual(row["scoring_func"], "softmax")
                    self.assertTrue(row["renormalize"])
                    self.assertEqual(row.get("num_expert_group", 1), 1)
                e, n, k = cfg["shape"]
                blocks = e if mod is grouped else 2 * e
                self.assertLess(blocks * n * k * 4 // cfg["chunks"], 2 * 1024**3)

    def test_sampler_crosses_chunk_boundary(self):
        for dtype, seed in ((torch.bfloat16, 75), (torch.float16, 193)):
            rng = torch.Generator().manual_seed(seed)
            expected = torch.randn((1 << 24) + 16, generator=rng).to(dtype).mul_(.02)
            state = rng.get_state()
            got = grouped.sample(expected.shape, dtype, rng.manual_seed(seed), .02)
            self.assertTrue(torch.equal(got, expected))
            self.assertTrue(torch.equal(rng.get_state(), state))

    def test_projection_and_gate(self):
        for case, cfg in grouped.CASES.items():
            p = cfg["other_shape"][0]
            with self.subTest(case=case), patch.dict(cfg, shape=[256, 128, 64], other_shape=[p, 64]):
                args, ref = grouped.inputs(case, 75)
                self.assertEqual(ref.shape, (p, 64 if cfg["activation"] else 128))
                self.assertEqual(args[2].tolist(), list(range(p // 256, p + 1, p // 256)))
                for variant in grouped.variants(case):
                    grouped.check(grouped.build(case, variant)(*args), ref)
                if cfg["activation"]:
                    a, b, ends = args
                    a.fill_(1)
                    b[:, :64].fill_(1 / 64)
                    b[:, 64:].fill_(-2 / 64)
                    expected = -2 * torch.nn.functional.silu(torch.ones_like(ref, dtype=torch.float32))
                    for variant in grouped.variants(case):
                        grouped.check(grouped.build(case, variant)(a, b, ends), expected.to(a.dtype))

    def test_missing_shared_branch(self):
        case, cfg = next(iter(qwen.CASES.items()))
        with patch.dict(cfg, shape=[128, 64, 128], other_shape=[512, 128]):
            args, expected = qwen.inputs(case, 193)
            for variant in qwen.variants(case):
                pair = qwen.forward(*args, cfg, variant)
                self.assertIsNone(pair[0])
                qwen.check(pair[1], expected)
                run = qwen.build(case, variant)
                qwen.check(run(*args), expected)
                with self.assertRaises(AssertionError):
                    qwen.check(run(args[0], -args[1], *args[2:]), expected)
            with self.assertRaises(AssertionError):
                qwen.tensor_output((torch.zeros_like(expected), expected))

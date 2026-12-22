import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_indexed, moe_indexed_xl as study
else:
    import moe_indexed
    import moe_indexed_xl as study


class IndexedXLTest(unittest.TestCase):
    def test_full_case_contract(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        entry = yaml.safe_load(spec.read_text("utf8"))[study.OP]
        inputs = entry["signature"]["inputs"]
        self.assertEqual(list(inputs), ["output", "hidden_states", "w_gate_up", "w_down", "topk_weights", "topk_ids"])
        self.assertEqual(study.OUT_INDEX, 0)
        self.assertTrue(inputs["output"]["mutated"] and inputs["output"]["write_only"])
        self.assertEqual(entry["signature"]["params"]["routed_scaling_factor"]["default"], 1.0)
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text("utf8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [c["name"] for c in cases if c["name"] not in moe_indexed.CASES])
        self.assertEqual(len(study.CASES), 6)
        for row in entry["workloads"]:
            if not row["label"].startswith("ds-v3-"):
                continue
            self.assertEqual(row.get("routed_scaling_factor", 1.0), 1.0)
            for dt in row["dtype_cases"]:
                cfg = study.CASES[row["label"] + "-" + dt["D"]]
                e, width, h = cfg["shape"]
                self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
                self.assertEqual(cfg["k"], row["K"])
                self.assertEqual(cfg["dtype"], dt["D"])
                self.assertTrue(cfg["large"])
                self.assertEqual(e * width * h * 3, 21 << 30)
                self.assertEqual((e * h * (width // 2)) % (1 << 24), 0)
                self.assertEqual(row["T"] % cfg["chunks"], 0)
                self.assertLessEqual(row["T"] * row["K"] // cfg["chunks"], 16)

    def test_two_seeds_inplace_and_route_coverage(self):
        # 缩小 H 和 F，保留 256 个专家、全部 token 以及每行的 8 条路由。
        for case, cfg in study.CASES.items():
            t, _ = cfg["other_shape"]
            small = dict(cfg, shape=[256, 32, 64], other_shape=[t, 64])
            with self.subTest(case=case), patch.dict(study.CASES, small=small), patch.dict(moe_indexed.CASES, small=small):
                for seed in (75, 193):
                    args, expected = study.inputs("small", seed)
                    output, x, gu, down, w, ids = args
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    self.assertTrue(torch.equal(output, torch.randn(t, 64, generator=gen).to(x.dtype)))
                    # 旧参考整张量生成权重，取同一份清单采样器的路由。
                    original, ref = moe_indexed.inputs("small", seed)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(args[1:], original, strict=True)))
                    self.assertTrue(torch.equal(expected, ref))
                    for variant in study.variants("small"):
                        run = study.build("small", variant)
                        output.fill_(torch.nan)
                        actual = run(*args)
                        self.assertIs(actual, output)
                        study.check(actual, ref)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args[1:], original, strict=True)))
                        with self.assertRaises(AssertionError):
                            study.check(run(output, x, gu, down, w, ids.roll(1, -1)), ref)
                        gate, up = gu.chunk(2, 1)
                        with self.assertRaises(AssertionError):
                            study.check(run(output, x, torch.cat((up, gate), 1), down, w, ids), ref)

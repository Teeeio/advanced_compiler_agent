"""验证 MHCPre 清单、台账、输入精度以及三个输出。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import mhc_pre
else:
    import mhc_pre


class MHCPreTest(unittest.TestCase):
    def test_spec(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/sequence_modeling.yaml"
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))[mhc_pre.OP]
        source = root / "scripts/verification/ledger/data/extra-team.json"
        ledger = json.loads(source.read_text(encoding="utf-8"))[mhc_pre.OP]
        self.assertEqual(list(mhc_pre.CASES), [r["name"] for r in ledger["cases"]])
        self.assertEqual(list(mhc_pre.CASES), [r["label"] for r in spec["workloads"]])
        self.assertEqual(spec["signature"]["params"]["sinkhorn_eps"]["default"], .02)
        for row in spec["workloads"]:
            cfg = mhc_pre.CASES[row["label"]]
            self.assertEqual(cfg["shape"], [row["B"], row["C"]])
            self.assertEqual(cfg["q"], row["Q"])
            self.assertEqual(row["Q"], cfg["streams"] ** 2 + 2 * cfg["streams"])
            self.assertEqual(row["sinkhorn_repeat"], 1)
            for key in ("alpha_pre", "alpha_post", "alpha_res"):
                self.assertEqual(row[key], 1.)

    def test_dual_seed(self):
        for case, cfg in mhc_pre.CASES.items():
            batch, channels = cfg["shape"]
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed):
                    args, expected = mhc_pre.inputs(case, seed)
                    original = tuple(x.clone() for x in args)
                    self.assertEqual([x.dtype for x in args], [torch.float32, torch.bfloat16, torch.float32])
                    self.assertEqual([x.shape for x in expected], [(batch, channels), (batch, channels // 4), (batch, 4)])
                    self.assertEqual([x.dtype for x in expected], [torch.bfloat16, torch.bfloat16, torch.float32])
                    for variant in mhc_pre.variants(case):
                        mhc_pre.check(mhc_pre.build(case, variant)(*args), expected)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, args)))
                    for index in range(3):
                        wrong = list(expected)
                        wrong[index] = wrong[index] + 1
                        with self.assertRaises(AssertionError):
                            mhc_pre.check(tuple(wrong), expected)

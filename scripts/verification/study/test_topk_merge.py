"""核对 Ascend 规格、台账用例以及易混淆的并列和空状态。"""
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import merge, topk
else:
    import merge
    import topk


class StudyTest(unittest.TestCase):
    def test_manifests(self):
        root = Path(__file__).resolve().parents[3]
        ledger = json.loads((root / "scripts/verification/ledger/data/base.json").read_text(encoding="utf-8"))
        for mod, filename in ((topk, "sampling.yaml"), (merge, "attention.yaml")):
            spec = root / "TileOPs-ascend950/src/tileops/manifest/spec" / filename
            rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[mod.OP]["workloads"]
            ids = []
            for row in rows:
                for dtype in row["dtype_cases"]:
                    case = f"{row['label']}-{dtype['T']}"
                    ids.append(case)
                    cfg = mod.CASES[case]
                    self.assertEqual(cfg["dtype"], dtype["T"])
                    if mod is topk:
                        ks = row["k_list"]
                        if isinstance(ks, str):
                            k, count = map(int, re.fullmatch(r"repeat\((\d+), (\d+)\)", ks).groups())
                            ks = [k] * count
                        self.assertEqual(cfg["ks"], ks)
                        self.assertEqual(cfg["shape"], [len(ks), row["V"]])
                    else:
                        self.assertEqual(cfg["shape"], [row["T_q"], row["H"], row["D"]])
            self.assertEqual(ids, list(mod.CASES))
            self.assertEqual(ids, [item["name"] for item in ledger["byOp"][mod.OP]["cases"]])

    def test_widths_and_seeds(self):
        for mod in (topk, merge):
            for case, cfg in mod.CASES.items():
                # 保留混合 k 的所有行，常规 CPU 回归只缩短其余用例的第一维。
                n = min(17, cfg["shape"][0])
                small = dict(shape=[n, *cfg["shape"][1:]])
                if mod is topk:
                    small["ks"] = cfg["ks"][:n]
                with self.subTest(case=case), patch.dict(cfg, small):
                    for seed in (75, 193):
                        args, expected = mod.inputs(case, seed)
                        before = [x.clone() for x in args]
                        for variant in mod.variants(case):
                            mod.check(mod.build(case, variant)(*args), expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))

    def test_tied_cutoff_and_identity(self):
        case = "gpt2-b17-mixed-float16"
        cfg = topk.CASES[case]
        x = torch.full(cfg["shape"], -1.0, dtype=torch.float16)
        x[:, :2] = 0
        x[:, 0] = -0.0
        k = torch.tensor(cfg["ks"], dtype=torch.int32)
        expected = x.clone()
        expected[:2, 2:] = -torch.inf
        for variant in topk.variants(case):
            topk.check(topk.build(case, variant)(x, k), expected)
        with self.assertRaises(AssertionError):
            topk.check(expected.abs().masked_fill(expected.isneginf(), -torch.inf), expected)

    def test_merge_extreme_scores(self):
        va = torch.tensor([float("nan"), 3, float("nan"), 2, 2], dtype=torch.float16).view(5, 1, 1)
        vb = torch.tensor([4, float("nan"), float("nan"), 7, 4], dtype=torch.float16).view(5, 1, 1)
        sa = torch.tensor([-torch.inf, 2, -torch.inf, 10000, -10000])[:, None]
        sb = torch.tensor([2, -torch.inf, -torch.inf, -10000, -10000])[:, None]
        v = torch.tensor([4, 3, 0, 2, 3], dtype=va.dtype).view_as(va)
        s = torch.logaddexp(sa, sb)
        case = "qwen3-235b-dcp-ragged-float16"
        for variant in merge.variants(case):
            merge.check(merge.build(case, variant)(va, sa, vb, sb), (v, s))
        with self.assertRaises(AssertionError):
            merge.check((v, s + 1), (v, s))


if __name__ == "__main__":
    unittest.main()

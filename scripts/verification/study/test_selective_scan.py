"""S6 序列扫描。核对台账、原始精度、分组广播、分段重置和有初态的单步递推。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import selective_scan as study
else:
    import selective_scan as study


class SelectiveScanTest(unittest.TestCase):
    def test_specs(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        rows = json.loads(ledger.read_text(encoding="utf-8"))["byOp"][study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows])
        entry = yaml.safe_load(spec.read_text(encoding="utf-8"))[study.OP]
        self.assertTrue(entry["signature"]["params"]["delta_softplus"]["default"])
        self.assertEqual(len(study.CASES), sum(len(r["dtype_cases"]) for r in entry["workloads"]))
        for row in entry["workloads"]:
            for dtype in row["dtype_cases"]:
                cfg = study.CASES[row["label"] + "-" + dtype["T"]]
                self.assertEqual(cfg["shape"], [row[key] for key in ("B", "D", "S")])
                self.assertEqual(cfg["dtype"], dtype["T"])
                self.assertEqual(cfg["extras"], tuple(row["some"]))
                self.assertEqual((cfg["groups"], cfg["state_size"]), (row["G"], row["N"]))
                self.assertEqual(row["S"] & (row["S"] - 1), 0)

    def test_double_seed(self):
        for case, cfg in study.CASES.items():
            b, d, s = cfg["shape"]
            # 单步按全部原尺寸；长序列的本地单测保留原长度、完整状态维和分组数。
            shape = [b, d, s] if s == 1 else [1, 32, s]
            with patch.dict(cfg, shape=shape):
                for seed in (75, 193):
                    args, ref = study.inputs(case, seed)
                    saved = [t.clone() for t in args]
                    self.assertEqual(ref[1].dtype, torch.float32)
                    self.assertEqual(len(args), 5 + len(cfg["extras"]))
                    for variant in study.variants(case):
                        with self.subTest(case=case, seed=seed, variant=variant):
                            actual = study.build(case, variant)(*args)
                            study.check(actual, ref)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))

    def test_packed_resets(self):
        case = "mamba-2.8b-packed-bfloat16"
        with patch.dict(study.CASES[case], shape=[1, 8, 4096]):
            args, ref = study.inputs(case, 75)
            ids = args[-1]
            starts = torch.nonzero(ids[0, 1:] != ids[0, :-1]).flatten() + 1
            self.assertEqual(starts.tolist(), [1024, 2539, 3112])
            changed = args[0].clone()
            changed[..., :3112] = 0
            for variant in study.variants(case):
                y, final = study.build(case, variant)(changed, *args[1:])
                study.check((y[..., 3112:], final), (ref[0][..., 3112:], ref[1]))
                self.assertTrue(torch.count_nonzero(y[..., :3112]) == 0)

    def test_grouped_channel_tails(self):
        case = "grouped-state-bfloat16"
        with patch.dict(study.CASES[case], shape=[2, 8 * 136, 8]):
            args, ref = study.inputs(case, 193)
            for variant in study.variants(case):
                study.check(study.build(case, variant)(*args), ref)

    def test_precision_per_output(self):
        y = torch.zeros(8, dtype=torch.bfloat16)
        state = torch.zeros(8, dtype=torch.float32)
        study.check((y + 0.01, state + 9e-6), (y, state))
        for actual in ((y, state + 2e-5), (y + 0.02, state), (y, state.half())):
            with self.assertRaises(AssertionError):
                study.check(actual, (y, state))


if __name__ == "__main__":
    unittest.main()

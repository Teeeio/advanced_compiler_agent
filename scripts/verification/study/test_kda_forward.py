"""KDA 单步原清单与 FP64 对照。保留双输出、归一化误差和清零查询负例。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import kda_forward as study
else:
    import kda_forward as study


class KDAForwardTest(unittest.TestCase):
    def test_specs(self):
        root = Path(__file__).resolve().parents[3]
        source = root / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        rows = json.loads(ledger.read_text(encoding="utf-8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows if "-decode-" in r["name"]])
        specs = yaml.safe_load(source.read_text(encoding="utf-8"))[study.OP]["workloads"]
        self.assertEqual(len(study.CASES), 8)
        for row in specs:
            if row["S"] != 1:
                continue
            cfg = study.CASES[row["label"] + "-bfloat16"]
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            self.assertEqual(row["dtype_cases"], [{"T": cfg["dtype"]}])
            self.assertEqual((row["H"], row["K"]), (row["HV"], row["V"]))
            self.assertEqual(row["some"], ["initial_state"])
            self.assertTrue(row["use_qk_l2norm_in_kernel"])

    def test_double_seed(self):
        # 选择两个 TP 布局的原始小批次，避免在开发机展开超大初末态。
        for case in ("kda-tp1-decode-b1-bfloat16", "kda-tp1-decode-b8-bfloat16", "kda-tp8-decode-b32-bfloat16"):
            for seed in (75, 193):
                args, expected = study.inputs(case, seed)
                saved = [x.clone() for x in args]
                for variant in study.variants(case):
                    with self.subTest(case=case, seed=seed, variant=variant):
                        run = study.build(case, variant)
                        out = run(*args)
                        study.check(out, expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                        control = run(torch.zeros_like(args[0]), *args[1:])
                        self.assertTrue(torch.equal(out[1], control[1]))
                        with self.assertRaises(AssertionError):
                            study.check(control, expected)

    def test_both_energy_and_pointwise(self):
        y = torch.full((32,), 1e-4, dtype=torch.bfloat16)
        state = torch.full((32,), 1e-4, dtype=torch.float32)
        for out in ((y * 0.8, state), (y, state * 0.8)):
            with self.assertRaises(AssertionError):
                study.check(out, (y, state))
        ref = torch.ones(4096)
        bad = ref.clone()
        bad[0] += 0.1
        with self.assertRaises(AssertionError):
            study.check((y, bad), (y, ref))


if __name__ == "__main__":
    unittest.main()

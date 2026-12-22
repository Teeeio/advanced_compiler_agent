"""线性注意力单步清单、完整形状双种子和状态精度测试。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import delta_recurrent, gdn_decode, gla_recurrent
else:
    import delta_recurrent
    import gdn_decode
    import gla_recurrent


class LinearDecodeTest(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/linear_attention.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = root / "scripts/verification/ledger/data"
        base = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        extra = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        for mod in (delta_recurrent, gla_recurrent):
            names = [r["name"] for r in (base | extra)[mod.OP]["cases"]]
            self.assertEqual(list(mod.CASES), names)
            for row in data[mod.OP]["workloads"]:
                name = row["label"] + ("-bfloat16" if mod is delta_recurrent else "")
                cfg = mod.CASES[name]
                self.assertEqual(cfg["shape"], [row[k] for k in ("B", "H", "DK", "DV")])
                self.assertEqual(row["dtype_cases"], [{"T": cfg["dtype"]}])
                if mod is gla_recurrent:
                    self.assertEqual(cfg["scale"], row["scale"])
        ids = [r["name"] for r in extra[gdn_decode.OP]["cases"]]
        self.assertEqual([x for x in ids if "decode" in x], list(gdn_decode.CASES))
        self.assertEqual(len(set(ids) - set(gdn_decode.CASES)), 7)
        rows = {r["label"]: r for r in data[gdn_decode.OP]["workloads"]}
        for name, cfg in gdn_decode.CASES.items():
            row = rows[name.removesuffix("-float16")]
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "H", "K")])
            self.assertEqual((cfg["value_heads"], row["V"], row["S"]), (row["HV"], row["K"], 1))
            self.assertEqual(row["some"], ["initial_state"])
            self.assertIn({"T": cfg["dtype"]}, row["dtype_cases"])
            for option in data[gdn_decode.OP]["signature"]["params"]:
                self.assertFalse(row.get(option))

    def test_full_shapes(self):
        for mod in (delta_recurrent, gla_recurrent, gdn_decode):
            for case in mod.CASES:
                for seed in (75, 193):
                    with self.subTest(module=mod.OP, case=case, seed=seed):
                        inputs, expected = mod.inputs(case, seed)
                        original = tuple(x.clone() for x in inputs)
                        self.assertEqual(expected[0].shape, inputs[2].shape)
                        self.assertEqual(expected[1].shape, inputs[-1].shape)
                        self.assertEqual(expected[1].dtype, inputs[-1].dtype)
                        for variant in mod.variants(case):
                            run = mod.build(case, variant)
                            out = run(*inputs)
                            mod.check(out, expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(inputs, original)))
                            # 旧状态不能冒充更新后的状态。
                            with self.assertRaises(AssertionError):
                                mod.check((out[0], inputs[-1][:1, :1]), (expected[0], expected[1][:1, :1]))

    def test_gdn_negative_controls(self):
        case = "q35-gva-decode-b1-float16"
        args, expected = gdn_decode.inputs(case, 193)
        for variant in gdn_decode.variants(case):
            for index in (0, 3):
                wrong = list(args)
                wrong[index] = torch.zeros_like(wrong[index])
                with self.assertRaises(AssertionError):
                    gdn_decode.check(gdn_decode.build(case, variant)(*wrong), expected)
        out, state = expected
        adjacent = torch.nextafter(out, torch.full_like(out, torch.inf))
        gdn_decode.check((adjacent, state), expected)
        with self.assertRaises(AssertionError):
            gdn_decode.check((adjacent, state + 1e-5), expected)

"""核对 SSD 两项框架对照的原始规格、台账和双种子结果。"""
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import coupling, state_passing
else:
    import coupling, state_passing


ROOT = Path(__file__).resolve().parents[3]


class StateCouplingTest(unittest.TestCase):
    def test_ledger_and_spec(self):
        spec = ROOT / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        data = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = ROOT / "scripts/verification/ledger/data"
        state = json.loads((ledger / "extra-team.json").read_text(encoding="utf-8"))
        chunk = json.loads((ledger / "base.json").read_text(encoding="utf-8"))["byOp"]
        for module, source in ((state_passing, state), (coupling, chunk)):
            self.assertEqual(list(module.CASES), [c["name"] for c in source[module.OP]["cases"]])
            self.assertEqual(len(module.CASES), sum(len(r["dtype_cases"]) for r in data[module.OP]["workloads"]))
        suffix = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
        for row in data[state_passing.OP]["workloads"]:
            label = "flat" if row["label"] == "mamba2-1p3b-flat" else row["label"].removeprefix("mamba2-")
            for dtype in row["dtype_cases"]:
                key = label + "-" + suffix[dtype["T"]]
                cfg = state_passing.CASES[key]
                self.assertEqual(cfg["shape"], [row[k] for k in ("B", "NC", "H", "N")])
                self.assertEqual(cfg["dtype"], dtype["T"])
                self.assertEqual(cfg["initial"], "initial_states" in row.get("some", []))
        for row in data[coupling.OP]["workloads"]:
            dtype = row["dtype_cases"][0]["T"]
            cfg = coupling.CASES[row["label"] + "-" + dtype]
            self.assertEqual(cfg["shape"], [row[k] for k in ("B", "S", "G", "N")])
            self.assertEqual(cfg["chunk_len"], row["chunk_len"])
            self.assertEqual(cfg["dtype"], dtype)

    def test_double_seed(self):
        for module in (state_passing, coupling):
            for case in module.CASES:
                for seed in (75, 193):
                    with self.subTest(case=case, seed=seed):
                        args, expected = module.inputs(case, seed)
                        saved = tuple(x.clone() for x in args)
                        if module is state_passing:
                            first = args[2] if len(args) == 3 else torch.zeros_like(expected[1])
                            self.assertTrue(torch.equal(expected[0][:, 0], first))
                        else:
                            self.assertEqual(expected[..., 0, 1].count_nonzero().item(), 0)
                        for variant in module.variants(case):
                            got = module.build(case, variant)(*args)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                            if module is coupling:
                                # 按块比较，限制多组长序列 assert_close 临时张量大小。
                                self.assertEqual(got.shape, expected.shape)
                                for actual, ref in zip(got.unbind(1), expected.unbind(1)):
                                    coupling.check(actual, ref)
                            else:
                                state_passing.check(got, expected)
                            del got

    def test_reject_changed_outputs(self):
        x = torch.zeros(2)
        with self.assertRaises(AssertionError):
            coupling.check(x + 0.01, x)
        with self.assertRaises(AssertionError):
            state_passing.check((x, x + 0.01), (x, x))

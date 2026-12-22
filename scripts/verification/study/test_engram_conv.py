"""Engram GateConv 前向同名用例。检查输出、舍入顺序、RMS 权重与因果边界。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import engram_conv
else:
    import engram_conv


class EngramConvTest(unittest.TestCase):
    def test_workloads(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/sequence_modeling.yaml"
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))[engram_conv.OP]
        data = root / "scripts/verification/ledger/data/base.json"
        ledger = json.loads(data.read_text(encoding="utf-8"))["byOp"][engram_conv.OP]
        names = {r["name"] for r in ledger["cases"]}
        original = {}
        for row in spec["workloads"]:
            dtype = row["dtype_cases"][0]["T"]
            name = row["label"] + "-" + dtype
            if name in names:
                original[name] = dict(shape=[row["M"], row["seq_len"], row["d"]], dtype=dtype,
                                      eps=spec["signature"]["params"]["eps"]["default"], backend="torch")
        self.assertEqual(engram_conv.CASES, original)

    def test_forward(self):
        for case in engram_conv.CASES:
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed):
                    args, ref = engram_conv.inputs(case, seed)
                    original = [x.clone() for x in args]
                    for variant in engram_conv.variants(case):
                        run = engram_conv.build(case, variant)
                        out = run(*args)
                        engram_conv.check(out, ref)
                        for i in range(1, 6):
                            self.assertTrue(torch.equal(out[i], ref[i]))
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(original, args)))
                        # 原参考的首输入清零负例。
                        with self.assertRaises(AssertionError):
                            engram_conv.check(run(torch.zeros_like(args[0]), *args[1:]), ref)
                        changed = args[2].clone()
                        changed[:, -1] = 0
                        perturbed = run(*args[:2], changed, *args[3:])
                        self.assertTrue(torch.equal(perturbed[0][:, :-1], out[0][:, :-1]))

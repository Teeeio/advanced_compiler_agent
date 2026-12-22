"""打包因果卷积规格核验，缩窄通道以低成本检查真实长度、变长边界和状态。"""
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import causal_conv
else:
    import causal_conv


class CausalConvTest(unittest.TestCase):
    def test_cases(self):
        root = Path(__file__).resolve().parents[3]
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))[causal_conv.OP]
        src = root / "scripts/verification/ledger/data/extra-team.json"
        cases = json.loads(src.read_text(encoding="utf-8"))[causal_conv.OP]["cases"]
        self.assertEqual(list(causal_conv.CASES), [r["name"] for r in cases])
        self.assertEqual(spec["signature"]["params"]["activation"]["default"], "silu")
        for row in spec["workloads"]:
            dtype = row["dtype_cases"][0]["T"]
            suffix = {"bfloat16": "-bf16", "float16": "-fp16"}[dtype]
            cfg = causal_conv.CASES[row["label"] + suffix]
            lengths = row["seq_lens"]
            if isinstance(lengths, str):
                length, count = re.fullmatch(r"repeat\((\d+), (\d+)\)", lengths).groups()
                lengths = [int(length)] * int(count)
            self.assertEqual(cfg["shape"], [row["Tt"], row["D"]])
            self.assertEqual(cfg["lengths"], lengths)
            self.assertEqual(cfg["dtype"], dtype)
            self.assertEqual(row["W"], 4)
            self.assertGreaterEqual(min(lengths), 3)
            self.assertEqual(cfg["bias"], "bias" in row["some"])
            self.assertEqual(cfg["initial"], "has_initial_state" in row["some"])
            self.assertEqual(cfg["large"], row["Tt"] == 32768)
            self.assertTrue(len(lengths) == 4 or (len(lengths) == 8 and len(set(lengths)) == 1))

    def test_all_lengths_and_states(self):
        for case, cfg in causal_conv.CASES.items():
            for seed in (75, 193):
                with self.subTest(case=case, seed=seed), patch.dict(cfg, shape=[cfg["shape"][0], 16]):
                    args, ref = causal_conv.inputs(case, seed)
                    x, weight, state, cu = args[:4]
                    self.assertEqual(cu.dtype, torch.int32)
                    self.assertEqual(cu.diff().tolist(), cfg["lengths"])
                    tails = torch.stack([x[end - 3:end].T for end in cu.tolist()[1:]])
                    self.assertTrue(torch.equal(ref[1], tails))
                    original = tuple(t.clone() for t in args)
                    for variant in causal_conv.variants(case):
                        run = causal_conv.build(case, variant)
                        out = run(*args)
                        causal_conv.check(out, ref)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, original)))
                        changed = run(x, weight, state + 1, *args[3:])
                        # 奇数序列和所有不带初态的序列均不得使用缓存。
                        for i, start in enumerate(cu.tolist()[:-1]):
                            same = torch.equal(changed[0][start:start + 3], out[0][start:start + 3])
                            self.assertEqual(same, not cfg["initial"] or i % 2 == 1)
                        with self.assertRaises(AssertionError):
                            causal_conv.check((out[0], out[1] + 1), ref)

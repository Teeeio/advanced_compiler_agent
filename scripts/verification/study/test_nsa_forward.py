"""用原清单核对 NSA 规格，以小请求验证抽块、计数和因果掩码。"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import nsa_forward as nsa
else:
    import nsa_forward as nsa


class NSAForwardTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[nsa.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))["byOp"][nsa.OP]["cases"]
        self.assertEqual(list(nsa.CASES), [r["name"] for r in cases])
        for row in rows:
            dtype = row["dtype_cases"][0]["T"]
            cfg = nsa.CASES[row["label"] + "-" + dtype]
            lengths = row["seq_lens"]
            if isinstance(lengths, str):
                n, count = map(int, lengths[7:-1].split(","))
                lengths = [n] * count
            self.assertEqual(cfg["lengths"], lengths)
            self.assertEqual(cfg["shape"], [sum(lengths), row["H"], row["D"]])
            self.assertEqual(cfg["other_shape"], [sum(lengths), row["H_kv"], row["D"]])
            self.assertEqual((cfg["dtype"], cfg["scale"], cfg["block"], cfg["selected"], cfg["causal"]),
                             (dtype, row["scale"], row["block_size"], row["SEL"], row["is_causal"]))

    def test_short_requests(self):
        for case, cfg in nsa.CASES.items():
            with self.subTest(case=case), patch.dict(cfg, lengths=[33, 71], shape=[104, *cfg["shape"][1:]],
                                                      other_shape=[104, *cfg["other_shape"][1:]]):
                for seed in (75, 193):
                    args, expected = nsa.inputs(case, seed)
                    q, k, v, ids, counts, offsets, tokens = args
                    self.assertEqual(offsets.tolist(), [0, 33, 104])
                    self.assertEqual(tokens[33].tolist(), [1, 0])
                    self.assertEqual(ids[33, 0].tolist(), [0] + [104] * (cfg["selected"] - 1))
                    if seed == 75:
                        original = args
                    else:
                        self.assertTrue(all(not torch.equal(x, y) for x, y in zip(original[:3], args[:3])))
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(original[3:], args[3:])))
                    # 独立检查每个请求的首行与末行，特别是非因果时首行可读本块后续内容。
                    for i in (0, 32, 33, 103):
                        req, pos = tokens[i].tolist()
                        lower, upper = offsets[req:req+2].tolist()
                        for head in range(k.shape[1]):
                            keys = [p for block in ids[i, head, :counts[i, head]].tolist()
                                    for p in range(block*32, (block+1)*32)
                                    if lower+p < upper and (not cfg["causal"] or p <= pos)]
                            idx = torch.tensor(keys) + lower
                            heads = slice(head*16, (head+1)*16)
                            s = q[i, heads].float() * cfg["scale"] @ k[idx, head].float().T
                            ref = s.softmax(-1) @ v[idx, head].float()
                            nsa.check(expected[i, heads], ref.to(q.dtype))
                    saved = tuple(x.clone() for x in args)
                    for variant in nsa.variants(case):
                        run = nsa.build(case, variant)
                        nsa.check(run(*args), expected)
                        self.assertTrue(all(torch.equal(a, b) for a, b in zip(args, saved)))
                        empty = run(q, k, v, ids, torch.zeros_like(counts), offsets, tokens)
                        self.assertEqual(torch.count_nonzero(empty).item(), 0)

    def test_precision(self):
        for dtype, tol in ((torch.float16, 1e-3), (torch.bfloat16, 1.6e-2)):
            ref = torch.zeros(1, dtype=dtype)
            nsa.check(ref + .99 * tol, ref)
            with self.assertRaises(AssertionError):
                nsa.check(ref + 1.1 * tol, ref)

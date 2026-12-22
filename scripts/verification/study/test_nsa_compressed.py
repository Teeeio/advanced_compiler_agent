"""核对压缩注意力的原清单、已结束块边界和两个输出。"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import nsa_compressed as nsa
else:
    import nsa_compressed as nsa


class NSACompressedTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[nsa.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-cases.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))[nsa.OP]["cases"]
        self.assertEqual(list(nsa.CASES), [r["name"] for r in cases])
        for row in rows:
            dtype = row["dtype_cases"][0]["T"]
            cfg = nsa.CASES[row["label"] + "-" + dtype]
            lengths = row["seq_lens"]
            if isinstance(lengths, str):
                n, count = map(int, lengths[7:-1].split(","))
                lengths = [n] * count
            self.assertEqual(cfg["lengths"], lengths)
            self.assertEqual(cfg["shape"], [sum(lengths), row["H"], row["DK"]])
            self.assertEqual(row["DK"], row["DV"])
            self.assertEqual(cfg["other_shape"], [row["C"], row["H_kv"], row["DK"]])
            self.assertEqual((cfg["dtype"], cfg["scale"], cfg["block"]), (dtype, row["scale"], row["bs"]))

    def test_partial_blocks_and_outputs(self):
        for case, cfg in nsa.CASES.items():
            with self.subTest(case=case), patch.dict(cfg, lengths=[33, 71], shape=[104, 32, 128],
                                                      other_shape=[5, 2, 128]):
                for seed in (75, 193):
                    args, expected = nsa.inputs(case, seed)
                    q, k, v, offsets, chunks, tokens = args
                    self.assertEqual(offsets.tolist(), [0, 33, 104])
                    self.assertEqual(chunks.tolist(), [0, 2, 5])
                    self.assertEqual(tokens[33].tolist(), [1, 0])
                    if seed == 75:
                        original = args
                    else:
                        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(original[:3], args[:3])))
                    out, lse = expected
                    self.assertEqual(lse.dtype, q.dtype)
                    for start, block in ((0, 0), (33, 2)):
                        for ref in expected:
                            self.assertEqual(ref[start:start+31].count_nonzero().item(), 0)
                        self.assertTrue(torch.equal(out[start+31], v[block].repeat_interleave(16, dim=0)))
                    # 仅第二个请求的前两块结束，最后一块还没有结束。
                    scores = q[-1, :16].float() @ k[2:4, 0].float().T * cfg["scale"]
                    y = scores.softmax(-1) @ v[2:4, 0].float()
                    nsa.check((out[-1, :16], lse[-1, :16]), (y.to(q.dtype), scores.logsumexp(-1).to(q.dtype)))
                    saved = tuple(x.clone() for x in args)
                    for variant in nsa.variants(case):
                        run = nsa.build(case, variant)
                        nsa.check(run(*args), expected)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(saved, args)))
                        # 原始精度控制中的反例为清空 Q。
                        with self.assertRaises(AssertionError):
                            nsa.check(run(torch.zeros_like(q), *args[1:]), expected)
                        changed = v.clone()
                        changed[[1, 4]] = 100.
                        nsa.check(run(q, k, changed, offsets, chunks, tokens), expected)

    def test_score_precision(self):
        for dtype, tol in ((torch.float16, 4e-3), (torch.bfloat16, 1.6e-2)):
            ref = torch.zeros(1, dtype=dtype)
            nsa.check((ref, ref + .99 * tol), (ref, ref))
            with self.assertRaises(AssertionError):
                nsa.check((ref, ref + 1.1 * tol), (ref, ref))
            with self.assertRaises(AssertionError):
                nsa.check((ref + 1.1 * tol, ref), (ref, ref))

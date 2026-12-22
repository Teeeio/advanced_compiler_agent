"""NSA TopK 原始清单、位序、因果与并列分数检查。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import nsa_topk as nsa
else:
    import nsa_topk as nsa


class NSATopKTest(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        entries = yaml.safe_load(spec.read_text(encoding="utf-8"))[nsa.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/extra-team.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))[nsa.OP]["cases"]
        self.assertEqual(list(nsa.CASES), [r["name"] for r in cases])
        for row in entries:
            lengths = row["seq_lens"]
            if isinstance(lengths, str):
                n, count = map(int, lengths[7:-1].split(","))
                lengths = [n] * count
            for item in row["dtype_cases"]:
                cfg = nsa.CASES[row["label"] + "-" + item["T"]]
                self.assertEqual(cfg["dtype"], item["T"])
                self.assertEqual(cfg["lengths"], lengths)
                self.assertEqual(cfg["shape"], [sum(lengths), row["H"], row["D"]])
                self.assertEqual(cfg["other_shape"], [row["C"], row["H_kv"], row["D"]])
                self.assertEqual((cfg["block"], cfg["selected"], cfg["scale"]),
                                 (row["bs"], row["selected_block_num"], row["scale"]))

    def test_two_request_boundaries(self):
        for dtype in ("float16", "bfloat16"):
            case = "prefill-ragged-" + dtype
            with patch.dict(nsa.CASES[case], lengths=[31, 513], shape=[544, 32, 128],
                            other_shape=[18, 2, 128]):
                for seed in (75, 193):
                    args, ref = nsa.inputs(case, seed)
                    q, k, offsets, chunks, tokens = args
                    self.assertEqual(offsets.tolist(), [0, 31, 544])
                    self.assertEqual(chunks.tolist(), [0, 1, 18])
                    self.assertEqual(tokens[31].tolist(), [1, 0])
                    self.assertTrue((ref[:63, :, 0] == 0).all() and (ref[:63, :, 1:] == -1).all())
                    self.assertEqual(ref[63, 0, :2].sort().values.tolist(), [0, 1])
                    self.assertEqual((ref[-1] >= 0).sum().item(), 32)
                    saved = tuple(x.clone() for x in args)
                    for variant in nsa.variants(case):
                        fn = nsa.build(case, variant)
                        nsa.check(fn(*args), ref)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(saved, args)))
                        # 每个请求前 32 行均无一般候选块，不得误选邻接请求的块。
                        out = fn(q, torch.zeros_like(k), offsets, chunks, tokens)
                        self.assertTrue(torch.equal(out[:63], ref[:63]))

    def test_original_controls_and_scores(self):
        ref = torch.tensor([[[0, 1, 2, 3, -1]]], dtype=torch.int32)
        ref.current = torch.tensor([[[3]]], dtype=torch.int32)
        ref.scores = torch.tensor([[[16., .25, 16., 16.]]])
        nsa.check(torch.tensor([[[3, 1, 0, 2, -1]]], dtype=torch.int32), ref)
        for values in ([-2]*5, [0, 1, 2, 3, 4], [0, 1, 2, 4, -1], [0, 1, 2, 2, -1],
                       [1, 0, 2, 3, -1], [0, -1, 2, 3, 1]):
            with self.subTest(values=values), self.assertRaises(AssertionError):
                nsa.check(torch.tensor([[values]], dtype=torch.int32), ref)
        # 同一个位置按原始分数比对，不要求在容差内的近似并列返回相同的编号。
        ref.current += 1
        ref.scores = torch.tensor([[[16., .25, 16., 16., .250003]]])
        other = torch.tensor([[[0, 4, 2, 3, -1]]], dtype=torch.int32)
        nsa.check(other, ref)
        ref.scores[..., 4] = .250004
        with self.assertRaises(AssertionError):
            nsa.check(other, ref)

"""核对非 FP8 分组 GEMM 的清单范围、有效行和两种权重布局。"""
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_grouped as grouped
else:
    import moe_grouped as grouped


class GroupedGemmTest(unittest.TestCase):
    def test_original_cases(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        rows = yaml.safe_load(spec.read_text(encoding="utf-8"))[grouped.OP]["workloads"]
        ledger = root / "scripts/verification/ledger/data/base.json"
        cases = json.loads(ledger.read_text(encoding="utf-8"))["byOp"][grouped.OP]["cases"]
        self.assertEqual(list(grouped.CASES), [r["name"] for r in cases[8:]])
        for row in rows[-9:]:
            self.assertEqual(row["dtype_cases"], [{"D": "bfloat16"}])
            cfg = grouped.CASES[row["label"] + "-bfloat16"]
            e, k, n = row["E"], row["K"], row["N"]
            self.assertEqual(cfg["activation"], row.get("activation"))
            self.assertEqual(cfg["bias"], row.get("some") == ["bias"])
            self.assertEqual(cfg["shape"], [e, 2*n if cfg["activation"] else n, k])
            self.assertLessEqual(math.prod(cfg["shape"]) * 2, 4 * 1024**3)
            self.assertEqual(cfg["masked"], "masked" in row["layout"])
            if cfg["masked"]:
                self.assertEqual(cfg["other_shape"], [e, row["layout"]["masked"]["max_m"], k])
            else:
                self.assertEqual(row["layout"]["contiguous"],
                                 dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                self.assertEqual(cfg["other_shape"], [row["P"], k])

    def test_reduced_width(self):
        # 保留专家数和所有路由行，仅在单测缩小输入和输出通道。
        for case, cfg in grouped.CASES.items():
            shape = [cfg["shape"][0], 32 if cfg["activation"] else 16, 16]
            with self.subTest(case=case), patch.dict(cfg, shape=shape, other_shape=cfg["other_shape"][:-1]+[16]):
                for seed in (75, 193):
                    args, ref = grouped.inputs(case, seed)
                    if seed == 75:
                        original = args[0].clone()
                    else:
                        self.assertFalse(torch.equal(args[0], original))
                    saved = tuple(x.clone() for x in args)
                    for variant in grouped.variants(case):
                        got = grouped.build(case, variant)(*args)
                        grouped.check(got, ref)
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, saved)))
                    if cfg["masked"]:
                        self.assertEqual(args[2].tolist(), [128, 64] * 16)
                        got[1, 64:].fill_(float("nan"))
                        grouped.check(got, ref)
                    got.flatten()[0] += 1
                    with self.assertRaises(AssertionError):
                        grouped.check(got, ref)

    def test_empty_experts_before_real_routes(self):
        case = "qwen3-30b-ep8-decode-bfloat16"
        with patch.dict(grouped.CASES[case], shape=[16, 16, 16], other_shape=[8, 16]):
            (a, b, meta), _ = grouped.inputs(case, 75)
            self.assertEqual(meta.tolist(), list(range(1, 9)) + [8] * 8)
            meta = torch.tensor([0] * 8 + list(range(1, 9)), dtype=torch.int32)
            expected = torch.stack([x.float() @ w.float().T for x, w in zip(a, b[8:])]).bfloat16()
            for variant in grouped.variants(case):
                got = grouped.build(case, variant)(a, b, meta)
                torch.testing.assert_close(got, expected)

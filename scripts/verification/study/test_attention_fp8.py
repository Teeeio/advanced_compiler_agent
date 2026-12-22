"""16 个 FP8 注意力规格。保留原始输入精度，测试 CPU 参考与两种逐字节解码路径。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import gqa_dense_fp8 as dense, gqa_varlen_fp8 as packed, gqa_paged_fp8 as paged, mla_paged_fp8 as mla
else:
    import gqa_dense_fp8 as dense
    import gqa_varlen_fp8 as packed
    import gqa_paged_fp8 as paged
    import mla_paged_fp8 as mla


def lengths(value):
    if isinstance(value, list):
        return value
    n, count = map(int, value.removeprefix("repeat(").removesuffix(")").split(","))
    return [n] * count


class AttentionFP8Test(unittest.TestCase):
    def test_original_specs(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/base.json"
        groups = json.loads(ledger.read_text("utf8"))["byOp"]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml"
        entries = yaml.safe_load(spec.read_text("utf8"))
        for mod, count in ((dense, 1), (packed, 5), (paged, 9), (mla, 1)):
            names = [r["name"] for r in groups[mod.OP]["cases"] if "float8_e4m3fn" in r["name"]]
            self.assertEqual(len(names), count)
            self.assertCountEqual(mod.CASES, names)
            for name, cfg in mod.CASES.items():
                row = next(r for r in entries[mod.OP]["workloads"] if name.startswith(r["label"] + "-float")
                           or name.startswith(r["label"] + "-bfloat"))
                self.assertTrue(row.get("is_causal", True))
                if mod in (dense, packed):
                    self.assertIn(dict(T=cfg["dtype"]), row["dtype_cases"])
                    self.assertEqual(cfg["out_dtype"], row["out_dtype"])
                    self.assertEqual(cfg["shape"][-2:], [row["H"], row["D"]])
                    self.assertEqual(cfg["other_shape"][-2:], [row["H_kv"], row["D"]])
                    if mod is dense:
                        self.assertEqual(cfg["shape"][:2], [row["B"], row["S_q"]])
                        self.assertEqual(cfg["other_shape"][:2], [row["B"], row["S_kv"]])
                    else:
                        self.assertEqual(cfg["q_lens"], lengths(row["q_lens"]))
                        self.assertEqual(cfg["kv_lens"], lengths(row["kv_lens"]))
                        self.assertEqual(cfg["shape"][0], row["T_q"])
                        self.assertEqual(cfg["other_shape"][0], row["T_kv"])
                        self.assertEqual(cfg["sinks"], "sinks" in row["some"])
                        self.assertEqual(cfg["window"], row.get("window_size_left", -1))
                else:
                    self.assertIn(dict(T=cfg["dtype"], KV=cfg["cache_dtype"]), row["dtype_cases"])
                    self.assertEqual(cfg["shape"][:2], [row["NP"], row["PS"]])
                    self.assertEqual(cfg["width"], row["W"])
                    if mod is paged:
                        self.assertEqual(cfg["shape"][2:], [row["H_kv"], row["D"]])
                        self.assertEqual(cfg["other_shape"], [row["T_q"], row["H"], row["D"]])
                        self.assertEqual(cfg["q_lens"], lengths(row["q_lens"]))
                        self.assertEqual(cfg["cache_lens"], lengths(row["cache_lens"]))
                        self.assertEqual(cfg["out_dtype"], row.get("out_dtype", cfg["dtype"]))
                        self.assertEqual(cfg["rotary"], row.get("rotary_dim", 0))
                        self.assertEqual(cfg["window"], row.get("window_size_left", -1))
                        self.assertEqual(row["SK"], [len(cfg["q_lens"]), row["H_kv"]] if cfg["per_head"] else [1])
                    else:
                        self.assertEqual(cfg["lengths"], lengths(row["cache_lens"]))
                        self.assertEqual(cfg["shape"][-1], row["DK"])
                        self.assertEqual(cfg["other_shape"], [len(cfg["lengths"]), row["S_q"], row["H"], row["DK"]])
                        self.assertEqual(cfg["rank"], row["kv_lora_rank"])

    def test_decode_and_output_contract(self):
        for mod in (dense, packed, paged, mla):
            for case, cfg in mod.CASES.items():
                if mod is dense:
                    small = dict(shape=[1, 19, 8, 128], other_shape=[1, 71, 2, 128])
                elif mod is packed:
                    small = dict(q_lens=[17, 0, 19], kv_lens=[21, 3, 290],
                                 shape=[36, 8, 128], other_shape=[314, 2, 128])
                elif mod is paged:
                    ps = cfg["shape"][1]
                    small = dict(q_lens=[17, 0, 19], cache_lens=[ps + 3, 0, ps * 2 + 7],
                                 shape=[9, ps, 2, 128], other_shape=[36, 8, 128], width=3)
                else:
                    small = dict(shape=[8, 64, 576], other_shape=[2, 1, 8, 576], lengths=[256, 256], width=4)
                with self.subTest(case=case), patch.dict(cfg, small):
                    for seed in (75, 193):
                        args, ref = mod.inputs(case, seed)
                        self.assertEqual(args[0].dtype, getattr(torch, cfg["dtype"]))
                        self.assertEqual(args[1].dtype, torch.float8_e4m3fn)
                        before = [x.view(torch.uint8).clone() for x in args]
                        for name in mod.variants(case):
                            run = mod.build(case, name)
                            actual = run(*args)
                            mod.check(actual, ref)
                            self.assertTrue(all(torch.equal(x.view(torch.uint8), y)
                                                for x, y in zip(args, before, strict=True)))
                        if mod is mla:
                            self.assertEqual(actual[0].dtype, torch.bfloat16)
                            self.assertEqual(actual[1].dtype, torch.float32)
                            with self.assertRaises(AssertionError):
                                mod.check(run(*args[:-1], torch.ones_like(args[-1])), ref)
                        else:
                            self.assertEqual(actual.dtype, getattr(torch, cfg["out_dtype"]))
                            with self.assertRaises(AssertionError):
                                mod.check(torch.zeros_like(actual), ref)

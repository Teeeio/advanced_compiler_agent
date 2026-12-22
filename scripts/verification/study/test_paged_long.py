import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import gqa_paged, gqa_paged_long as gqa, mla_paged, mla_paged_long as mla
else:
    import gqa_paged
    import gqa_paged_long as gqa
    import mla_paged
    import mla_paged_long as mla


class LongPagedTest(unittest.TestCase):
    def test_manifest_and_coverage(self):
        root = Path(__file__).resolve().parents[3]
        entries = yaml.safe_load((root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml").read_text("utf8"))
        ledger = json.loads((root / "scripts/verification/ledger/data/base.json").read_text("utf8"))["byOp"]
        for old, mod, count in ((gqa_paged, gqa, 12), (mla_paged, mla, 1)):
            self.assertEqual(len(mod.CASES), count)
            self.assertFalse(old.CASES.keys() & mod.CASES.keys())
            historical = [r["name"] for r in ledger[mod.OP]["cases"] if "float8_" not in r["name"]]
            self.assertEqual(set(historical), old.CASES.keys() | mod.CASES.keys())
            for row in entries[mod.OP]["workloads"]:
                for dt in row["dtype_cases"]:
                    name = f"{row['label']}-{dt['T']}-{dt['KV']}"
                    if name not in mod.CASES:
                        continue
                    cfg = mod.CASES[name]
                    self.assertEqual(cfg["dtype"], dt["T"])
                    self.assertEqual(cfg["width"], row["W"])
                    self.assertEqual(dt["KV"], dt["T"])
                    self.assertIsNone(row.get("sm_scale"))
                    if mod is mla:
                        self.assertEqual(cfg["shape"], [row["NP"], row["PS"], row["DK"]])
                        self.assertEqual(cfg["other_shape"], [64, 1, row["H"], row["DK"]])
                        self.assertEqual(row["cache_lens"], "repeat(32768, 64)")
                        self.assertEqual(row["PS"] * row["W"], 32768)
                        self.assertEqual(cfg["rank"], row["kv_lora_rank"])
                        self.assertEqual(64 % cfg["chunks"], 0)
                        continue
                    self.assertEqual(cfg["shape"], [row["NP"], row["PS"], row["H_kv"], row["D"]])
                    self.assertEqual(cfg["other_shape"], [row["T_q"], row["H"], row["D"]])
                    self.assertEqual(cfg["causal"], row.get("is_causal", True))
                    self.assertEqual(cfg["window"], row.get("window_size_left", -1))
                    self.assertEqual(cfg["sinks"], "sinks" in row.get("some", []))
                    for field in ("q_lens", "cache_lens"):
                        lens = cfg[field]
                        self.assertIn(row[field], (lens, f"repeat({lens[0]}, {len(lens)})" if len(set(lens)) == 1 else ""))
                    self.assertEqual(bool(cfg["rotary"]), row.get("pos_encoding_mode") == "rope")
                    if cfg["rotary"]:
                        self.assertEqual(cfg["rotary"], row.get("rotary_dim", row["D"]))
                        self.assertEqual(row.get("rope_layout", "neox"),
                                         "neox" if cfg["rotary"] == row["D"] else "interleaved")

    def test_gqa_window_boundary_and_noncausal(self):
        cfg = dict(shape=[4, 4, 2, 16], other_shape=[2, 4, 16], q_lens=[2],
                   cache_lens=[10], width=4, window=2, causal=True, rotary=0, sinks=False, dtype="float16")
        with patch.dict(gqa.CASES, small=cfg):
            (q, k, v, table, lengths, cu), _ = gqa.inputs("small", 75)
            q.zero_()
            v.zero_()
            v[table[0, 1], 2] = 3  # position 6, at the inclusive lower boundary for query 8
            v[table[0, 2], 1] = 6  # position 9
            v[table[0, 2], 2] = 1000  # stale cache tail
            for name in gqa.variants("small"):
                run = gqa.build("small", name)
                cfg.update(causal=True, window=2)
                y = run(q, k, v, table, lengths, cu)
                self.assertTrue((y[0] == 1).all() and (y[1] == 2).all())
                cfg.update(causal=False, window=-1)
                self.assertTrue((run(q, k, v, table, lengths, cu) == 0.9).all())

    def test_gqa_ragged_and_sinks(self):
        for case in ("qwen-ragged-rope-float16-float16", "gpt-oss-sink-mixed-bfloat16-bfloat16"):
            for seed in (75, 193):
                args, ref = gqa.inputs(case, seed)
                self.assertEqual(args[5][2], args[5][3])
                for variant in gqa.variants(case):
                    gqa.check(gqa.build(case, variant)(*args), ref)

    def test_mla_lse_and_order(self):
        cfg = dict(shape=[32, 64, 576], other_shape=[4, 1, 128, 576], width=8, rank=512, chunks=2, dtype="bfloat16")
        with patch.dict(mla.CASES, small=cfg):
            for seed in (75, 193):
                args, ref = mla.inputs("small", seed)
                for name in mla.variants("small"):
                    run = mla.build("small", name)
                    mla.check(run(*args), ref)
                    q, cache, table, lengths = args
                    with self.assertRaises(AssertionError):
                        mla.check(run(q, cache, table, lengths - 64), ref)
                    with self.assertRaises(AssertionError):
                        mla.check(run(q, cache, table.flip(0), lengths), ref)

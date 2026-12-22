"""核对 7 GiB 规格。缩小投影宽度，保留 token、专家、路由和分块数。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import moe_grouped_large as grouped, moe_shared_large as shared
else:
    import moe_grouped_large as grouped
    import moe_shared_large as shared


class LargeMoE(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        path = root / "TileOPs-ascend950/src/tileops/manifest/spec/moe.yaml"
        ops = yaml.safe_load(path.read_text("utf8"))
        for mod, count in ((grouped, 3), (shared, 7)):
            self.assertEqual(len(mod.CASES), count)
            names = [r["name"] for r in ledger[mod.OP]["cases"] if r["name"] in mod.CASES]
            self.assertEqual(list(mod.CASES), names)
            for row in ops[mod.OP]["workloads"]:
                name = row["label"] + "-bfloat16" + ("-float32" if row.get("out_dtype") else "")
                if name not in mod.CASES:
                    continue
                cfg = mod.CASES[name]
                self.assertEqual(row["dtype_cases"], [{"D": cfg["dtype"]}])
                if mod is grouped:
                    self.assertEqual(cfg["shape"], [row["E"], row["N"], row["K"]])
                    self.assertEqual(cfg["other_shape"], [row["P"], row["K"]])
                    self.assertEqual(cfg["out_dtype"], row.get("out_dtype", "bfloat16"))
                    self.assertEqual(row["layout"]["contiguous"],
                                     dict(packing="tight", metadata_kind="physical_psum", alignment=1))
                    self.assertEqual(row["P"] % row["E"], 0)
                else:
                    self.assertEqual(cfg["shape"], [row["E"], 2 * row["F"], row["H"]])
                    self.assertEqual(cfg["other_shape"], [row["T"], row["H"]])
                    self.assertEqual(cfg["shared"], row["S"])
                    self.assertEqual(cfg["scale"], row["routed_scaling_factor"])
                    self.assertEqual(cfg["k"], row["top_k"])
                    self.assertEqual(row["E"] % row["top_k"], 0)
                    self.assertTrue(row["renormalize"])
                    self.assertEqual(row["scoring_func"], "sigmoid")
                    self.assertEqual(row["some"], ["correction_bias", "shared_w_gate_up"])

    def test_decode_and_prefill_types(self):
        for case, cfg in grouped.CASES.items():
            p = cfg["other_shape"][0]
            with self.subTest(case=case), patch.dict(cfg, shape=[256, 64, 128], other_shape=[p, 128]):
                args, ref = grouped.inputs(case, 75)
                self.assertEqual(ref.dtype, getattr(torch, cfg["out_dtype"]))
                for variant in grouped.variants(case):
                    grouped.check(grouped.build(case, variant)(*args), ref)
                if ref.dtype == torch.float32:
                    with self.assertRaises(AssertionError):
                        grouped.check(ref + .02, ref)

    def test_both_outputs_and_routing(self):
        for case, seed in (("glm45-t1-bfloat16", 75), ("glm45-t4096-bfloat16", 193)):
            t = shared.CASES[case]["other_shape"][0]
            with patch.dict(shared.CASES[case], shape=[160, 64, 128], shared=32, other_shape=[t, 128]):
                args, ref = shared.inputs(case, seed)
                for variant in shared.variants(case):
                    run = shared.build(case, variant)
                    out = run(*args)
                    self.assertEqual(out[0].shape, (t, 128))
                    self.assertEqual(out[1].shape, (t, 128))
                    shared.check(out, ref)
                alt = ref[1].clone()
                for row, choices in ref[1].alternatives.items():
                    alt[row] = choices[-1]
                shared.check((ref[0], alt), ref)
                with self.assertRaises(AssertionError):
                    shared.check((torch.zeros_like(ref[0]), ref[1]), ref)
                x, logits, gu, down, bias, sg, sd = args
                with self.assertRaises(AssertionError):
                    shared.check(run(x, logits, gu, down, -bias, sg, sd), ref)

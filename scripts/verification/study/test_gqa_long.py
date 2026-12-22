import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

if __package__:
    from . import gqa_bwd, gqa_dense_bwd, gqa_bwd_long, gqa_dense_bwd_long
else:
    import gqa_bwd, gqa_dense_bwd, gqa_bwd_long, gqa_dense_bwd_long


class LongGQA(unittest.TestCase):
    def test_manifest_and_ledger(self):
        root = Path(__file__).resolve().parents[3]
        specs = yaml.safe_load((root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml").read_text("utf8"))
        folder = root / "scripts/verification/ledger/data"
        ledger = json.loads((folder / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((folder / "extra-cases.json").read_text("utf8")))
        for mod in (gqa_bwd_long, gqa_dense_bwd_long):
            ids = {x["name"] for x in ledger[mod.OP]["cases"] if "-long" in x["name"]}
            self.assertEqual(ids, set(mod.CASES))
            self.assertEqual(len(ids), 8)
            for r in specs[mod.OP]["workloads"]:
                if r["S"] != 2048:
                    continue
                self.assertTrue(r["is_causal"])
                for pair in r["dtype_cases"]:
                    cfg = mod.CASES[f"{r['label']}-{pair['T']}"]
                    self.assertEqual(cfg["shape"], [r["B"], r["S"], r["H"], r["D"]])
                    self.assertEqual(cfg["other_shape"], [r["B"], r["S"], r["H_kv"], r["D"]])
                    self.assertEqual(cfg["dtype"], pair["T"])

    def test_contract_against_independent_short_implementations(self):
        for mod, short in ((gqa_bwd_long, gqa_bwd), (gqa_dense_bwd_long, gqa_dense_bwd)):
            for name in ("llama-8b-short-float16", "llama-70b-short-mha-bfloat16"):
                cfg = short.CASES[name]
                small = dict(cfg, shape=[1, 128, *cfg["shape"][2:]], other_shape=[1, 128, *cfg["other_shape"][2:]])
                with patch.dict(mod.CASES, {name: small}), patch.dict(short.CASES, {name: small}):
                    args, ref = mod.inputs(name, 75)
                    old_args, old_ref = short.inputs(name, 75)
                    for a, b in zip(args, old_args, strict=True):
                        torch.testing.assert_close(a, b)
                    mod.check(ref, old_ref)
                    for v in mod.variants(name):
                        mod.check(mod.build(name, v)(*args), old_ref)
                    with self.assertRaises(AssertionError):
                        mod.check((ref[0], ref[1], torch.zeros_like(ref[2])), old_ref)


if __name__ == "__main__":
    unittest.main()

"""Ledger and attention.yaml coverage, full CPU comparisons and untouched pages."""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import kv_gather, kv_write, kv_mla
else:
    import kv_gather
    import kv_write
    import kv_mla


class CacheTest(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[3]
        manifest = yaml.safe_load((root / "TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml").read_text("utf8"))
        data = root / "scripts/verification/ledger/data"
        ledger = json.loads((data / "base.json").read_text("utf8"))["byOp"]
        ledger.update(json.loads((data / "extra-team.json").read_text("utf8")))
        for mod in (kv_gather, kv_write, kv_mla):
            rows = [c["name"] for c in ledger[mod.OP]["cases"] if "fp8" not in c["name"]]
            self.assertEqual(list(mod.CASES), rows)
            cases = [(r, dtype) for r in manifest[mod.OP]["workloads"] for dtype in r["dtype_cases"]
                     if dtype["KV"] != "float8_e4m3fn"]
            for (r, dtype), (name, cfg) in zip(cases, mod.CASES.items(), strict=True):
                self.assertTrue(name.startswith(r["label"]))
                self.assertEqual(cfg["dtype"], dtype["KV"])
                if mod is kv_gather:
                    self.assertEqual(cfg["shape"], [r["NP"], r["PS"], *r["E"]])
                    self.assertEqual(cfg["other_shape"], [r["T_q"], *r["E"]])
                    self.assertEqual(cfg["width"], r["W"])
                    self.assertEqual(len(cfg["lengths"]) * r["W"], r["NP"])
                elif mod is kv_write:
                    self.assertEqual(cfg["shape"], [r["N"], r["H_kv"], r["D"]])
                    self.assertEqual(cfg["other_shape"], [r["NP"], r["PS"], r["H_kv"], r["D"]])
                else:
                    self.assertEqual([r["NP"], r["PS"], r["DC"], r["PE"]], [2048, 64, 512, 64])
                    self.assertEqual(cfg["shape"], [r.get("N", sum(r.get("seq_lens", []))), 512])
                    self.assertEqual(cfg["rope"], r.get("fuse_rope", False))

    def test_full_sizes(self):
        for mod in (kv_gather, kv_write):
            for case in mod.CASES:
                for seed in (75, 193):
                    args, ref = mod.inputs(case, seed)
                    for variant in mod.variants(case):
                        with self.subTest(case=case, seed=seed, variant=variant):
                            mod.check(mod.build(case, variant)(*args), ref)
                    del args, ref

    def test_write_skips_and_boundaries(self):
        case = "odd-tokens-and-page-float16"
        args, _ = kv_write.inputs(case, 75)
        k, v, keys, values, slots = args
        slots[:] = torch.tensor([34, -1, 0, 7, 6, 14, 13])
        expected = keys.clone(), values.clone()
        for i, slot in enumerate(slots.tolist()):
            if slot >= 0:
                expected[0].flatten(0, 1)[slot] = k[i]
                expected[1].flatten(0, 1)[slot] = v[i]
        before = keys.clone(), values.clone()
        for variant in kv_write.variants(case):
            kv_write.check(kv_write.build(case, variant)(*args), expected)
            kv_write.check((keys, values), before)
        with self.assertRaises(AssertionError):
            kv_write.check(expected[::-1], expected)


if __name__ == "__main__":
    unittest.main()

"""全尺寸 CPU 双种子检查。原始状态在重复调用时保持不变，新状态参与验证。"""
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import conv_update, recurrent
else:
    import conv_update
    import recurrent


class DecodeTest(unittest.TestCase):
    def test_case_ids_and_parameters(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/mamba.yaml"
        specs = yaml.safe_load(spec.read_text(encoding="utf-8"))
        ledger = json.loads((root / "scripts/verification/ledger/data/base.json").read_text(encoding="utf-8"))
        for mod in (recurrent, conv_update):
            perf = root / "operators" / mod.OP / "perf/perf.json"
            data = json.loads(perf.read_text(encoding="utf-8"))
            if mod is recurrent:
                ids = [r["workload_id"] for r in data["latency_us"]["cases"]]
            else:
                ids = [r["case"] for r in data["cases"]]
                self.assertEqual(specs[mod.OP]["signature"]["params"]["activation"]["default"], "silu")
            self.assertEqual(list(mod.CASES), ids)
            self.assertEqual([r["name"] for r in ledger["byOp"][mod.OP]["cases"]], ids)
            manifest = []
            for row in specs[mod.OP]["workloads"]:
                for dtype in row["dtype_cases"]:
                    case = f"{row['label']}-{dtype['T']}"
                    manifest.append(case)
                    cfg = mod.CASES[case]
                    self.assertEqual(cfg["dtype"], dtype["T"])
                    if mod is recurrent:
                        self.assertEqual(row["G"], 1)
                        self.assertEqual(cfg["shape"], [row[k] for k in ("B", "H", "P", "N")])
                    else:
                        self.assertEqual(row["W"], 4)
                        self.assertEqual(cfg["shape"], [row["B"], row["D"]])
                        self.assertEqual(cfg["bias"], "bias" in row.get("some", []))
            self.assertEqual(manifest, ids)

    def test_full_shapes_both_seeds(self):
        for mod in (recurrent, conv_update):
            for case, cfg in mod.CASES.items():
                for seed in (75, 193):
                    with self.subTest(case=case, seed=seed):
                        args, ref = mod.inputs(case, seed)
                        if mod is recurrent:
                            a, dt, x, b_in, c_in, state = args
                            self.assertTrue(torch.equal(a, a[:, :1, :1].expand_as(a)))
                            self.assertTrue(torch.equal(dt, dt[..., :1].expand_as(dt)))
                            self.assertEqual(list(state.shape), cfg["shape"])
                            self.assertEqual(x.dtype, getattr(torch, cfg["dtype"]))
                        else:
                            self.assertEqual(len(args), 3 + cfg["bias"])
                        before = [x.clone() for x in args]
                        for variant in mod.variants(case):
                            out = mod.build(case, variant)(*args)
                            mod.check(out, ref)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))
                            if mod is conv_update:
                                self.assertTrue(torch.equal(out[1][..., -1], args[0]))
                                self.assertTrue(torch.equal(out[1][..., :2], args[2][..., 1:]))
            for bad in ((ref[0] + 1, ref[1]), (ref[0], ref[1] + 1)):
                with self.assertRaises(AssertionError):
                    mod.check(bad, ref)


if __name__ == "__main__":
    unittest.main()

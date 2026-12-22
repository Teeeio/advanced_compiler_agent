"""CPU checks of the 12 original workloads, both tensor outputs and the order-20 basis."""
import ast
import csv
import json
import unittest
from pathlib import Path

import torch
import yaml

if __package__:
    from . import hadamard, ssd
else:
    import hadamard
    import ssd

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "TileOPs-ascend950/src/tileops"


class StudyTest(unittest.TestCase):
    def test_frozen_workloads(self):
        for mod, spec in ((ssd, "mamba"), (hadamard, "transform")):
            path = SRC / f"manifest/spec/{spec}.yaml"
            rows = yaml.safe_load(path.read_text(encoding="utf-8"))[mod.OP]["workloads"]
            perf = ROOT / "operators" / mod.OP / "perf"
            if mod is ssd:
                with (perf / "summary.csv").open(encoding="utf-8") as f:
                    ids = [row["case"] for row in csv.DictReader(f)]
                for row in rows:
                    cfg = ssd.CASES[f"{row['label']}-{row['out_dtype']}"]
                    self.assertEqual(cfg["shape"], [row["B"], row["S"], row["H"]])
                    self.assertEqual(cfg["dtype"], row["out_dtype"])
                    self.assertEqual(cfg["chunk_len"], row["chunk_len"])
                    self.assertEqual(cfg["bias"], "dt_bias" in row.get("some", []))
                    self.assertTrue(row["dt_softplus"])
            else:
                data = json.loads((perf / "per_case.json").read_text(encoding="utf-8"))
                ids = [row["case"] for row in data["cases"]]
                for row in rows:
                    for dtype in row["dtype_cases"]:
                        cfg = hadamard.CASES[f"{row['label']}-{dtype['T']}"]
                        self.assertEqual(cfg["shape"], row["B"] + [row["n"]])
                        self.assertEqual(cfg["dtype"], dtype["T"])
                        self.assertEqual(cfg["base_order"], row.get("base_order", 1))
            self.assertEqual(list(mod.CASES), ids)

    def test_base20_matches_source(self):
        path = SRC / "kernels/transform/call_spec.py"
        node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(n, ast.AnnAssign) and n.target.id == "HADAMARD_BASES")
        self.assertEqual(hadamard.BASE20, ast.literal_eval(node.value)[20])

    def test_full_shapes_both_seeds(self):
        for mod in (ssd, hadamard):
            for case in mod.CASES:
                for seed in (75, 193):
                    with self.subTest(case=case, seed=seed):
                        args, expected = mod.inputs(case, seed)
                        if mod is ssd:
                            self.assertEqual(len(args), 2 + mod.CASES[case]["bias"])
                            self.assertTrue((args[1] <= 0).all())
                        before = [x.clone() for x in args]
                        for variant in mod.variants(case):
                            mod.check(mod.build(case, variant)(*args), expected)
                            self.assertTrue(all(torch.equal(x, y) for x, y in zip(args, before)))

    def test_reject_bad_outputs(self):
        _, (dt, prefix) = ssd.inputs("mamba2-780m-float16", 75)
        for wrong in ((dt + 1, prefix), (dt, prefix + 1), (dt, prefix.half())):
            with self.assertRaises(AssertionError):
                ssd.check(wrong, (dt, prefix))
        _, y = hadamard.inputs("llama-8b-decode-bfloat16", 193)
        with self.assertRaises(AssertionError):
            hadamard.check(y + 1, y)


if __name__ == "__main__":
    unittest.main()

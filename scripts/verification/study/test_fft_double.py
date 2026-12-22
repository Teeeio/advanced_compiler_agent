"""两种双精度 Stockham 实现在原始 4K、1M 规格上的独立验证。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import fft_double as study
else:
    import fft_double as study


class DoubleFFTTest(unittest.TestCase):
    def test_original_shapes(self):
        root = Path(__file__).resolve().parents[3]
        ledger = root / "scripts/verification/ledger/data/extra-team.json"
        rows = json.loads(ledger.read_text("utf8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows if r["name"].endswith("-complex128")])
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/fft.yaml"
        shapes = {row["label"] + "-complex128": row["B"] + [row["n"]]
                  for row in yaml.safe_load(spec.read_text("utf8"))[study.OP]["workloads"]
                  if {"T": "complex128"} in row["dtype_cases"]}
        self.assertEqual(shapes, {case: cfg["shape"] for case, cfg in study.CASES.items()})

    def test_full_precision_both_seeds(self):
        for case in study.CASES:
            for seed in (75, 193):
                (x,), ref = study.inputs(case, seed)
                self.assertEqual(x.dtype, torch.complex128)
                saved = x.clone()
                table = study._twiddles(x.shape[-1], x.device)
                self.assertTrue(all(t.dtype == torch.float64 for pair in table for t in pair))
                for variant in study.variants(case):
                    with self.subTest(case=case, seed=seed, variant=variant):
                        out = study.build(case, variant)(x)
                        self.assertEqual(out.dtype, torch.complex128)
                        self.assertEqual(out.shape, x.shape)
                        study.check(out, ref)
                        self.assertTrue(torch.equal(x, saved))

    def test_rejects_demotion_and_threshold_violations(self):
        case = "throughput-4k-complex128"
        for variant in study.variants(case):
            with self.assertRaises(TypeError):
                study.build(case, variant)(torch.zeros(4096, dtype=torch.complex64))
        (x,), ref = study.inputs(case, 75)
        with self.assertRaises(AssertionError):
            study.check(torch.fft.fft(x.cfloat()).cdouble(), ref)
        for n, atol in ((4096, 1e-8), (1 << 20, 2e-11)):
            z = torch.zeros(n, dtype=torch.complex128)
            study.check(z + .99j * atol, z)
            with self.assertRaises(AssertionError):
                study.check(z + 1.01j * atol, z)

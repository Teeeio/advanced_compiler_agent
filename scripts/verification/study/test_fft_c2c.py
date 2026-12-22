"""校验 FFT 原始复数规格、输出精度和拒绝降精度。"""
import json
from pathlib import Path
import unittest

import torch
import yaml

if __package__:
    from . import fft_c2c as study
else:
    import fft_c2c as study


class FFTStudyTest(unittest.TestCase):
    def test_specs(self):
        root = Path(__file__).resolve().parents[3]
        spec = root / "TileOPs-ascend950/src/tileops/manifest/spec/fft.yaml"
        ledger = root / "scripts/verification/ledger/data/extra-team.json"
        rows = json.loads(ledger.read_text(encoding="utf-8"))[study.OP]["cases"]
        self.assertEqual(list(study.CASES), [r["name"] for r in rows if r["name"].endswith("-complex64")])
        cases = {r["label"] + "-complex64": r["B"] + [r["n"]]
                 for r in yaml.safe_load(spec.read_text(encoding="utf-8"))[study.OP]["workloads"]
                 if {"T": "complex64"} in r["dtype_cases"]}
        self.assertEqual(cases, {case: cfg["shape"] for case, cfg in study.CASES.items()})
        self.assertEqual(len(cases), 8)

    def test_full_shapes(self):
        for case in study.CASES:
            for seed in (75, 193):
                (x,), expected = study.inputs(case, seed)
                saved = x.clone()
                for variant in study.variants(case):
                    with self.subTest(case=case, seed=seed, variant=variant):
                        out = study.build(case, variant)(x)
                        self.assertEqual(out.dtype, torch.complex64)
                        self.assertEqual(out.shape, x.shape)
                        study.check(out, expected)
                        self.assertTrue(torch.equal(x, saved))

    def test_dtype_and_threshold(self):
        case = "latency-4k-complex64"
        for variant in study.variants(case):
            with self.assertRaises(TypeError):
                study.build(case, variant)(torch.zeros(4096, dtype=torch.complex128))
        for n, tol in ((4096, 1e-4), (65536, 1.5e-3)):
            z = torch.zeros(n, dtype=torch.complex64)
            study.check(z + tol * 0.99j, z)
            with self.assertRaises(AssertionError):
                study.check(z + tol * 1.01j, z)


if __name__ == "__main__":
    unittest.main()

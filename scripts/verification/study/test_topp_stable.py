"""CPU regression tests. No NPU timing or qualification is implied."""
import csv
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import topp, topp_stable as study
else:
    import topp
    import topp_stable as study


class TopPStable(unittest.TestCase):
    def test_contract_and_bits(self):
        import torch

        self.assertIs(study.CASES, topp.CASES)
        self.assertIs(study.inputs, topp.inputs)
        self.assertIs(study.check, topp.check)
        for name, cfg in study.CASES.items():
            self.assertEqual(cfg["shape"][1] % 16, 0)
            tiny = dict(cfg, shape=[7, 512])
            with patch.dict(study.CASES, {name: tiny}):
                for seed in (75, 193):
                    (x, p), expected = study.inputs(name, seed)
                    original = x.clone(), p.clone()
                    for variant in study.variants(name):
                        study.check(study.build(name, variant)(x, p), expected)
                        study.check(x, original[0])
                        self.assertTrue(torch.equal(p, original[1]))

    def test_ties_and_endpoints(self):
        import torch

        x = torch.tensor([[2., 2., 1., -0.] + [-1000.] * 12] * 3)
        p = torch.tensor([0., .25, 1.])
        for variant in study.variants("test"):
            study.check(study.build("test", variant)(x, p), topp.reference(x, p))

    def test_linux_avx512_first_row_counts(self):
        # Replay just the recorded p=1 rows. This check does not substitute
        # for comparing every bit against the full live worker reference.
        import torch

        path = Path(__file__).resolve().parents[3] / "reports/verification/910b2c-study/recheck/topp-diagnostic.csv"
        with path.open(encoding="utf-8") as f, patch.object(study, "sys") as system, \
                patch.object(torch.backends.cpu, "get_cpu_capability", return_value="AVX512"):
            system.platform = "linux"
            for row in csv.DictReader(f):
                name, seed = row["case"], int(row["seed"])
                cfg = study.CASES[name]
                x = torch.randn(1, cfg["shape"][1], generator=torch.Generator().manual_seed(seed))
                out = study.build(name, "torch_lane_amin")(x.to(getattr(torch, cfg["dtype"])), torch.ones(1))
                self.assertEqual(int(out.isneginf().sum()), int(row["ref_mask_row0"]), (name, seed))


if __name__ == "__main__":
    unittest.main()

"""Check the endpoint experiment and the isolated threshold benchmark on CPU."""
import unittest
from unittest.mock import patch

if __package__:
    from . import topp, topp_fix, topp_threshold
else:
    import topp, topp_fix, topp_threshold


class TopPStudy(unittest.TestCase):
    def test_no_change_to_reference_or_distribution(self):
        self.assertIs(topp_fix.inputs, topp.inputs)
        self.assertIs(topp_fix.CASES, topp.CASES)
        self.assertEqual(list(topp_threshold.CASES), list(topp.CASES))
        for dtype in ("float16", "bfloat16", "float32"):
            with patch.dict(topp.CASES, {"small": dict(shape=[9, 259], dtype=dtype)}):
                for seed in (75, 193):
                    args, ref = topp_threshold.inputs("small", seed)
                    for module, values in ((topp_threshold, args), (topp_fix, args[:2])):
                        for variant in module.variants("small"):
                            result = module.build("small", variant)(*values)
                            module.check(result, ref)

    def test_endpoints_and_ties(self):
        import torch

        peak = torch.tensor(2.).log().item()
        logits = torch.tensor([[peak, 0., 0.], [peak, 0., 0.], [3., 4., 5.],
                               [0., -1000., -torch.inf], [torch.inf, -0., 2.],
                               [torch.nan, 1., 2.], [-torch.inf] * 3])
        p = torch.tensor([0.5, 0.5001, 0., 1., 0.1, 0., 0.75])
        expected = topp.reference(logits, p)
        for variant in topp_fix.variants("test"):
            topp_fix.check(topp_fix.build("test", variant)(logits, p), expected)

    def test_strict_failure_details(self):
        import torch

        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            expected = torch.tensor([[1., 2.], [-torch.inf, -0.]], dtype=dtype)
            out = torch.tensor([[-torch.inf, 2.], [1., 0.]], dtype=dtype)
            with self.assertRaisesRegex(AssertionError, r"row0=1 rest=2 extra_mask=1 missed_mask=1 bits=1 first=\(0,0\)"):
                topp_fix.check(out, expected)


if __name__ == "__main__":
    unittest.main()

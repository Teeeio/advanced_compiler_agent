"""用 CPU 递推交叉验证两个设备候选，不读取或替代归档的 FLA 输出。"""
import sys
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import delta_fla, delta_verified as study
else:
    import delta_fla
    import delta_verified as study


class TestVerifiedDelta(unittest.TestCase):
    def test_original_contract(self):
        self.assertEqual(study.OP, "DeltaNetFwdOp")
        self.assertEqual(study.CPU_INPUTS, (6,))
        self.assertIs(study.check, delta_fla.check)
        self.assertCountEqual(study.CASES, delta_fla.CASES)
        for case, cfg in study.CASES.items():
            self.assertEqual(cfg["backend"], "torch")
            self.assertEqual(len(study.variants(case)), 2)
            for key, value in delta_fla.CASES[case].items():
                self.assertEqual(value, cfg[key])
            with self.assertRaises(ValueError):
                study.build(case, "unknown")

    def test_both_seeds_and_all_input_layouts(self):
        for case, cfg in study.CASES.items():
            if cfg["packed"]:
                lengths = [65] * 4 if case.startswith("varlen-4x") else [1, 63, 64, 129]
                size = dict(lengths=lengths, shape=[1, sum(lengths), 2, 16])
            else:
                size = dict(shape=[2, 1 if cfg["shape"][1] == 1 else 257, 2, 16])
            with self.subTest(case=case), patch.dict(cfg, size), patch.dict(delta_fla.CASES[case], size):
                for seed in (75, 193):
                    args, ref = delta_fla.inputs(case, seed)
                    self.assertEqual(len(args), 7)
                    saved = [x.clone() if x is not None else None for x in args]
                    for name in study.variants(case):
                        actual = study.build(case, name)(*args)
                        study.check(actual, ref)
                        self.assertTrue(all(a is b if a is None else torch.equal(a, b)
                                            for a, b in zip(args, saved, strict=True)))
                        self.assertEqual(actual[1].dtype, torch.float32)
                        self.assertEqual(actual[0].dtype, args[0].dtype)

    def test_actual_packed_offsets_and_initial_states(self):
        case = "varlen-ragged-bfloat16"
        cfg = dict(shape=[1, 193, 2, 32], lengths=[1, 63, 64, 65])
        with patch.dict(study.CASES[case], cfg), patch.dict(delta_fla.CASES[case], cfg):
            args, expected = delta_fla.inputs(case, 193)
            q, k, v, beta, initial, cu, host = args
            self.assertIsNone(host)
            shifted = torch.tensor([0, 3, 50, 77, 193])
            target = delta_fla._recurrent(q, k, v, beta, initial, shifted, False)
            for name in study.variants(case):
                fn = study.build(case, name)
                result = fn(q, k, v, beta, initial, shifted, host)
                study.check(result, target)
                with self.assertRaises(AssertionError):
                    study.check(result, expected)
                no_initial = fn(q, k, v, beta, torch.zeros_like(initial), cu, host)
                with self.assertRaises(AssertionError):
                    study.check(no_initial, expected)
                no_query = fn(torch.zeros_like(q), *args[1:])
                self.assertFalse(no_query[0].count_nonzero())
                self.assertTrue(torch.equal(no_query[1], fn(*args)[1]))
                with self.assertRaises(AssertionError):
                    study.check(no_query, expected)


def replay():
    for case in study.CASES:
        for seed in (75, 193):
            args, expected = delta_fla.inputs(case, seed)
            for name in study.variants(case):
                actual = study.build(case, name)(*args)
                study.check(actual, expected)
        print(case, "both CPU variants matched the recurrence for 75 and 193", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "replay":
        replay()
    else:
        unittest.main()

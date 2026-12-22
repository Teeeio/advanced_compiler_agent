"""GLAFwdOp 候选的 CPU 对照，不代替真实 FLA 输出验证。"""
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import gla_fla, gla_verified as study
else:
    import gla_fla
    import gla_verified as study


class VerifiedGLATest(unittest.TestCase):
    def test_original_contract(self):
        self.assertEqual(study.OP, "GLAFwdOp")
        self.assertEqual(study.CPU_INPUTS, (6,))
        self.assertIs(study.check, gla_fla.check)
        self.assertEqual(list(study.CASES), list(gla_fla.CASES))
        self.assertEqual(len(study.CASES), 12)
        for case, cfg in study.CASES.items():
            self.assertEqual(cfg["backend"], "torch")
            self.assertEqual(len(study.variants(case)), 2)
            for key, value in gla_fla.CASES[case].items():
                self.assertEqual(cfg[key], value)

    def test_all_paths_with_and_without_optional_inputs(self):
        for case, cfg in study.CASES.items():
            b, s, _, _ = cfg["shape"]
            n = 1 if s == 1 else 193
            lengths = [1, 63, 65, 64] if cfg["packed"] else None
            state_shape = [len(lengths) if lengths else b, 2, 16, 16]
            with self.subTest(case=case), patch.dict(gla_fla.CASES[case], shape=[b, n, 2, 16],
                                                     state_shape=state_shape, lengths=lengths):
                for seed in (75, 193):
                    args, ref = gla_fla.inputs(case, seed)
                    self.assertEqual(len(args), 7)
                    saved = tuple(None if x is None else x.clone() for x in args)
                    for variant in study.variants(case):
                        out, state = study.build(case, variant)(*args)
                        self.assertEqual(out.dtype, args[0].dtype)
                        self.assertEqual(state.dtype, torch.float32)
                        study.check((out, state), ref)
                        for x, orig in zip(args, saved, strict=True):
                            if orig is not None:
                                self.assertTrue(torch.equal(x, orig))

    def test_actual_offsets_reset_every_state(self):
        # 两份输入的四个浮点流、初态和总长度完全相同。只有段边界改变。
        case = "varlen-ragged-float16"
        cfg = gla_fla.CASES[case]
        with patch.dict(cfg, shape=[1, 197, 2, 16], state_shape=[4, 2, 16, 16]):
            for host in (False, True):
                cfg["cpu_offsets"] = host
                cfg["lengths"] = [1, 63, 65, 68]
                a, ref_a = gla_fla.inputs(case, 193)
                cfg["lengths"] = [79, 1, 37, 80]
                b, ref_b = gla_fla.inputs(case, 193)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a[:5], b[:5], strict=True)))
                self.assertFalse(torch.equal(a[5], b[5]))
                for variant in study.variants(case):
                    run = study.build(case, variant)
                    for args, expected in ((a, ref_a), (b, ref_b)):
                        actual = run(*args)
                        study.check(actual, expected)
                        torch.testing.assert_close(actual[1], expected[1], atol=1e-6, rtol=1e-5)
                    with self.assertRaises(AssertionError):
                        study.check(actual, ref_a)

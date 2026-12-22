import unittest
from unittest.mock import patch

import torch

from study import select_window as op


class WindowTest(unittest.TestCase):
    def test_original_decode(self):
        case = "ds-v32-topk-decode-b1"
        for seed in (75, 193):
            args, expected = op.inputs(case, seed)
            for variant in op.variants(case):
                out = op.build(case, variant)(*args)
                self.assertEqual(out.dtype, torch.int32)
                self.assertEqual(out.shape, expected.shape)
                op.check(out, expected)
                out[..., 0] = out[..., 1]
                with self.assertRaises(AssertionError):
                    op.check(out, expected)

    def test_prefill_axis_and_padding(self):
        for case in ("prefill-k1024", "prefill-k2048"):
            spec = op.CASES[case]
            self.assertEqual(spec["shape"], [1, 32768, 65536, 1])
            with patch.dict(spec, shape=[1, 12, 65536, 1]):
                args, expected = op.inputs(case, 75)
                for variant in op.variants(case):
                    run = op.build(case, variant)
                    op.check(run(*args), expected)
                    scores, lo, hi = args
                    out = run(scores, lo + 4, hi.fill_(7))
                    self.assertEqual(out[0, 0].sort().values.flatten()[:4].tolist(), [4, 5, 6, 65536])
                    hi.fill_(65536)

    def test_tied_boundary(self):
        scores = torch.tensor([[[[2.], [2.], [1.]]]])
        expected = torch.tensor([[[[0]]]], dtype=torch.int32)
        expected.scores = scores
        op.check(expected + 1, expected)
        with self.assertRaises(AssertionError):
            op.check(expected + 2, expected)

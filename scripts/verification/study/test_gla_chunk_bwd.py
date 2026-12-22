import unittest
import torch

if __package__:
    from . import gla_chunk_bwd as study
else:
    import gla_chunk_bwd as study


class GLABackward(unittest.TestCase):
    def test_full_gradients(self):
        self.assertEqual(len(study.CASES), 8)
        for case, seed in (("train-2k-float16", 75), ("train-2k-bfloat16", 193)):
            args, expected = study.inputs(case, seed)
            self.assertEqual(len(expected), 4)
            self.assertTrue(all(x.dtype == torch.float32 for x in expected))
            self.assertEqual(args[4].shape, (2, 33, 4, 64, 64))
            for name in study.variants(case):
                study.check(study.build(case, name)(*args), expected)
            for i in range(4):
                bad = list(expected)
                bad[i] = torch.zeros_like(expected[i])
                with self.assertRaises(AssertionError):
                    study.check(bad, expected)

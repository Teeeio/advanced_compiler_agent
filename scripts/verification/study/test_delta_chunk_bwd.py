import unittest
import torch

if __package__:
    from . import delta_chunk_bwd as study
else:
    import delta_chunk_bwd as study


class DeltaBackward(unittest.TestCase):
    def test_all_four_gradients(self):
        self.assertEqual(len(study.CASES), 9)
        for case, seed in (("deltanet-1.3b-train-bf16-128", 193), ("train-2k-fp16", 75)):
            args, expected = study.inputs(case, seed)
            self.assertEqual(len(args), 10)
            self.assertEqual(len(expected), 4)
            self.assertEqual(expected[-1].shape, args[4].shape)
            for name in study.variants(case):
                study.check(study.build(case, name)(*args), expected)
            with self.assertRaises(AssertionError):
                study.check((*expected[:3], torch.ones_like(expected[3])), expected)

"""Compare all encodings and both neighbors of every FP32 rounding boundary."""
import unittest

import torch

from study.fp8_bytes import decode, encode


class Storage(unittest.TestCase):
    def test_decode_all_bytes(self):
        x = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).view(16, 16).T
        torch.testing.assert_close(decode(x), x.float(), equal_nan=True, atol=0, rtol=0)
        self.assertTrue(torch.equal(decode(x).signbit(), x.float().signbit()))

    def test_ties_and_neighbors(self):
        values = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        middle = (values[1:] + values[:-1]) / 2
        middle = torch.cat((middle, torch.tensor([464.])))
        above = torch.nextafter(middle, torch.full_like(middle, float("inf")))
        below = torch.nextafter(middle, torch.zeros_like(middle))
        x = torch.cat((values, middle, above, below, torch.tensor([480., float("inf"), float("nan")])))
        x = torch.stack((x, -x))
        self.assertTrue(torch.equal(encode(x).view(torch.uint8), x.to(torch.float8_e4m3fn).view(torch.uint8)))

    def test_random_half_and_float(self):
        gen = torch.Generator().manual_seed(75)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.randn(256, 256, generator=gen).mul(120).to(dtype)
            self.assertTrue(torch.equal(encode(x).view(torch.uint8), x.to(torch.float8_e4m3fn).view(torch.uint8)))

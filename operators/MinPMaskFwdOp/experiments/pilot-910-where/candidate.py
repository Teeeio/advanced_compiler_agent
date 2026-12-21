"""Ascend 910B2C, BF16 logits [1, 128256] with FP32 min_p [1]."""

import torch

__all__ = ["build"]


def build():
    def below_threshold(x, y):
        values = x.float()
        threshold = values.amax(-1, keepdim=True) + y[:, None].log()
        return values < threshold

    def baseline(x, y):
        return x.masked_fill(below_threshold(x, y), -float("inf"))

    def candidate(x, y):
        return torch.where(below_threshold(x, y), -float("inf"), x)

    return baseline, candidate

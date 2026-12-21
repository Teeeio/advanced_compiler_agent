"""Ascend 910B2C, BF16 [1, 4096] with BF16 weight [4096]."""

import torch
import torch_npu

__all__ = ["build"]


def build():
    def baseline(x, y):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
                * y.float()).bfloat16()

    def candidate(x, y):
        return torch_npu.npu_rms_norm(x, y, epsilon=1e-6)[0]

    return baseline, candidate

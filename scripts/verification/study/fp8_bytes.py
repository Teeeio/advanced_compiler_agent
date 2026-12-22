"""E4M3FN storage for 910 framework comparisons. This does not use native FP8 arithmetic."""
from functools import cache


@cache
def table(device):
    import torch

    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(device)


def decode(x):
    import torch

    if x.dtype != torch.float8_e4m3fn:
        raise TypeError("expected E4M3FN")
    index = x.view(torch.uint8).reshape(-1).long()
    return table(x.device).index_select(0, index).view(x.shape)


def encode(x):
    """Round FP32 to nearest even, including the subnormal interval and signed zero."""
    import torch

    value = x.float().contiguous()
    magnitude = value.abs()
    bits = magnitude.view(torch.int32)
    # E4M3 has 20 fewer mantissa bits. Break exact ties using the last retained bit.
    rounded = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - (127 - 7) * 8
    small = (magnitude * 512).round().int()
    code = torch.where(magnitude < 2 ** -6, small, rounded).clamp_max(127)
    sign = (value.view(torch.int32) < 0).int() * 128
    return (code + sign).to(torch.uint8).view(torch.float8_e4m3fn)

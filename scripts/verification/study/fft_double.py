"""FFTC2CFwdOp 两项 complex128 对照。实部、虚部及旋转表全程使用 FP64。"""
from functools import cache

if __package__:
    from .fft_c2c import OP, variants
else:
    from fft_c2c import OP, variants


CASES = {
    "throughput-4k-complex128": dict(shape=[64, 4096], dtype="complex128", backend="torch"),
    "scientific-1m-complex128": dict(shape=[4, 1 << 20], dtype="complex128", backend="torch"),
}


def inputs(case, seed):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(CASES[case]["shape"], dtype=torch.complex128, device="cpu", generator=gen)
    return (x,), torch.fft.fft(x, dim=-1)


@cache
def _twiddles(n, device):
    import torch

    # 与 fft_c2c 的 Stockham 顺序相同。常量在 CPU 用双精度生成，首次对照时传到运行设备。
    levels = []
    for stage in range(n.bit_length() - 1):
        half = n >> (stage + 1)
        phase = -torch.pi * torch.arange(half, dtype=torch.float64, device="cpu") / half
        levels.append((phase.cos().to(device), phase.sin().to(device)))
    return levels


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    n = CASES[case]["shape"][-1]

    def run(x):
        if x.dtype != torch.complex128:
            raise TypeError("complex128 required")
        real, imag = torch.view_as_real(x).unbind(-1)
        for stage, (cos, sin) in enumerate(_twiddles(n, x.device)):
            shape = (-1, 1 << stage, 2, n >> (stage + 1))
            ra, rb = real.reshape(shape).unbind(2)
            ia, ib = imag.reshape(shape).unbind(2)
            dr, di = ra - rb, ia - ib
            if variant == "torch_stockham":
                wr = dr * cos - di * sin
                wi = di * cos + dr * sin
            else:
                wr = torch.addcmul(dr * cos, di, sin, value=-1)
                wi = torch.addcmul(di * cos, dr, sin)
            real = torch.cat((ra + rb, wr), dim=1)
            imag = torch.cat((ia + ib, wi), dim=1)
        return torch.view_as_complex(torch.stack((real, imag), dim=-1).view(*x.shape, 2))

    return run


def check(out, expected):
    import torch

    # 原 FFTWorkload.verification 的双精度容差。按复数模逐元素检查。
    n = expected.shape[-1]
    atol = 1e-8 if n < 1 << 15 else 2e-11 * (n / (1 << 20))**.5
    torch.testing.assert_close(out, expected, atol=atol, rtol=1e-8, equal_nan=True)

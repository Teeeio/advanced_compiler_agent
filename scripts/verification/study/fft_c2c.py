"""FFTC2CFwdOp 的 complex64 分解对照。无 FP64 路径时不接收两项 complex128。"""
from functools import cache

OP = "FFTC2CFwdOp"
CASES = {
    f"{label}-complex64": dict(shape=shape, dtype="complex64", backend="torch")
    for label, shape in (
        ("latency-4k", [4096]),
        ("throughput-4k", [64, 4096]),
        ("longconv-16k", [64, 16384]),
        ("longconv-64k", [8, 65536]),
        ("spectrogram-1k", [256, 1024]),
        ("fnet-512", [4096, 512]),
        ("shortconv-64", [65536, 64]),
        ("spectrogram-1k-b300", [300, 1024]),
    )
}


def inputs(case, seed):
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(CASES[case]["shape"], dtype=torch.complex64, device="cpu", generator=rng)
    return (x,), torch.fft.fft(x, dim=-1)


@cache
def _twiddles(n, device):
    """沿用原 Ascend 实现，固定旋转因子用 FP64 构造一次，在运算设备上保存 FP32 表。"""
    import torch

    levels = []
    for stage in range(n.bit_length() - 1):
        half = n >> (stage + 1)
        phase = -torch.pi * torch.arange(half, dtype=torch.float64, device="cpu") / half
        levels.append((phase.cos().float().to(device), phase.sin().float().to(device)))
    return levels


def variants(case):
    return {
        "torch_stockham": "沿末轴做基 2 Stockham 蝶形，分开计算旋转因子复乘的四个乘积",
        "torch_stockham_addcmul": "按同一顺序做蝶形，旋转因子复乘用 addcmul 合并乘加",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    n = CASES[case]["shape"][-1]

    def run(x):
        if x.dtype != torch.complex64:
            raise TypeError("complex64 required")
        real, imag = torch.view_as_real(x).unbind(-1)
        for stage, (cos, sin) in enumerate(_twiddles(n, x.device)):
            # 每级的和、差分别放在前/后半分组，输出已按频率自然排序。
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

    n = expected.shape[-1]
    atol = 1e-4 if n < 1 << 15 else 6e-3 * (n / (1 << 20))**0.5
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=atol)

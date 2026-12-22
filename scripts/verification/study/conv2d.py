"""Conv2dFwdOp framework comparison. Charge input, filter and output reorders."""
from hashlib import sha256

OP = "Conv2dFwdOp"
_FP16 = ("float16",)
_BOTH = ("float16", "bfloat16")
# The manifest uses square spatial dimensions and symmetric parameters.
# label, N, C_in, H=W, C_out, kernel, stride, padding, dilation, groups, dtypes
_DENSE = (
    ("resnet-3x3", 2, 64, 56, 64, 3, 1, 1, 1, 1, _BOTH),
    ("stem", 1, 3, 112, 64, 3, 2, 1, 1, 1, _FP16),
    ("stage-down-3x3", 1, 128, 56, 256, 3, 2, 1, 1, 1, _FP16),
    ("highres", 1, 256, 112, 512, 3, 1, 1, 1, 1, _FP16),
    ("midres", 1, 64, 56, 128, 5, 1, 2, 1, 1, _FP16),
    ("stage-down-5x5", 1, 128, 56, 256, 5, 2, 2, 1, 1, _FP16),
    ("stride2", 1, 128, 28, 128, 3, 2, 1, 1, 1, ("bfloat16",)),
    ("resnet-1x1", 2, 64, 56, 256, 1, 1, 0, 1, 1, _BOTH),
    ("bottleneck-expand", 2, 128, 28, 512, 1, 1, 0, 1, 1, _FP16),
    ("bottleneck-reduce", 2, 512, 28, 128, 1, 1, 0, 1, 1, _FP16),
    ("late-stage-1x1", 1, 256, 14, 1024, 1, 1, 0, 1, 1, _FP16),
    ("classifier-1x1", 1, 512, 7, 2048, 1, 1, 0, 1, 1, _FP16),
)
_NO_BIAS_ONLY = (
    ("deeplabv3-aspp", 1, 2048, 32, 256, 3, 1, 12, 12, 1, _FP16),
    ("mbv2-depthwise", 1, 32, 56, 32, 3, 1, 1, 1, 32, _FP16),
    ("resnext-grouped-3x3", 1, 128, 28, 256, 3, 1, 1, 1, 32, _FP16),
)
CASES = {
    f"{label}{'-bias' if bias else ''}-{dtype}": dict(
        shape=[n, ci, h, h], other_shape=[co, ci // groups, k, k],
        stride=stride, padding=pad, dilation=dilation, groups=groups,
        bias=bias, dtype=dtype, backend="torch",
    )
    for bias, rows in ((False, _DENSE + _NO_BIAS_ONLY), (True, _DENSE))
    for label, n, ci, h, co, k, stride, pad, dilation, groups, types in rows
    for dtype in types
}


def inputs(case, seed):
    import torch
    import torch.nn.functional as F

    cfg = CASES[case]
    # 75 maps to the delivery seed SHA256(case_id)[:4] little-endian, 193 to
    # SHA256(case_id + ":193")[:4]. CPU RNG does not replay historical NPU bits.
    key = case if seed == 75 else f"{case}:{seed}"
    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(sha256(key.encode()).digest()[:4], "little"))
    dtype = getattr(torch, cfg["dtype"])
    x = torch.randn(cfg["shape"], dtype=dtype, device="cpu", generator=gen)
    weight = torch.randn(cfg["other_shape"], dtype=dtype, device="cpu", generator=gen)
    bias = torch.zeros(len(weight), dtype=dtype, device="cpu") if cfg["bias"] else None
    xf, wf = x.float(), weight.float()
    ref = F.conv2d(xf, wf, None if bias is None else bias.float(), cfg["stride"],
                   cfg["padding"], cfg["dilation"], cfg["groups"]).to(dtype)
    # The study checker receives only the untouched CPU reference and the output.
    # Keep the input-dependent tolerance with this reference, off the timed path.
    ref.conv_scale = weight[0].numel() ** 0.5 * (
        xf.nan_to_num(0, 0, 0).square().mean() * wf.nan_to_num(0, 0, 0).square().mean()
    ).sqrt().item()
    return ((x, weight) if bias is None else (x, weight, bias)), ref


def variants(case):
    return {
        "torch_nchw": "连续 NCHW 输入和 OIHW 权重直接调用 conv2d",
        "torch_channels_last": "输入和权重显式重排为通道在末的存储布局，计入重排和恢复连续 NCHW 输出的开销",
    }


def build(case, variant):
    import torch.nn.functional as F

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]

    def run(x, weight, bias=None):
        if variant == "torch_channels_last":
            x = x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
            weight = weight.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        return F.conv2d(x, weight, bias, cfg["stride"], cfg["padding"],
                        cfg["dilation"], cfg["groups"]).contiguous()

    return run


def check(out, expected):
    import torch

    # operators/Conv2dFwdOp/tests/test_conv2d.py::_check for odd FP16/BF16 filters.
    if not out.is_contiguous():
        raise AssertionError("Conv2d output must be contiguous NCHW")
    tol = 1e-3 if expected.dtype == torch.float16 else 1.6e-2
    torch.testing.assert_close(out, expected, atol=max(tol, tol * expected.conv_scale),
                               rtol=tol, equal_nan=True)
    # assert_close has checked that NaNs and signed infinities coincide.
    finite = torch.isfinite(expected)
    a = out.masked_fill(~finite, 0).double()
    b = expected.masked_fill(~finite, 0).double()
    if (a - b).square().sum() > 1e-3 * (a.square() + b.square()).sum():
        raise AssertionError("Conv2d squared energy relative error exceeds 1e-3")

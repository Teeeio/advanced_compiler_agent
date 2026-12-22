"""CausalConv1dUpdateFwdOp 单步对照。返回 SiLU 输出和滚动后的状态，不修改计时输入。"""

OP = "CausalConv1dUpdateFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[b, d], dtype=dtype, bias=bias, backend="torch")
    for label, b, d, dtype, bias in (
        ("mamba2-2.7b-decode-b1", 1, 5376, "bfloat16", True),
        ("mamba2-2.7b-decode-b64", 64, 5376, "bfloat16", True),
        ("mamba2-2.7b-decode-b256", 256, 5376, "bfloat16", True),
        ("qwen3-next-decode-b64", 64, 8192, "float16", False),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, d = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # workloads.mamba.CausalConv1dUpdateFwdCall，先转换到输入精度再缩放卷积权重。
    x, weight, state = (torch.randn(shape, dtype=torch.float32, generator=rng, device="cpu").to(dtype)
                        for shape in ((b, d), (d, 4), (b, d, 3)))
    weight = weight * 0.25
    args = (x, weight, state)
    xp = torch.cat([state.float(), x.float()[:, :, None]], dim=-1)
    acc = (xp * weight.float()).sum(-1)
    if cfg["bias"]:
        bias = torch.randn(d, dtype=torch.float32, generator=rng, device="cpu").to(dtype)
        args += (bias,)
        acc = acc + bias.float()
    return args, (torch.nn.functional.silu(acc).to(dtype), xp[:, :, 1:].to(dtype).contiguous())


def variants(case):
    return {
        "torch_window_sum": "拼接四个采样点，沿窗口轴加权归约",
        "torch_four_taps": "展开四个采样点，逐项累加，直接拼接下一状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(x, weight, state, bias=None):
        w = weight.float()
        if variant == "torch_window_sum":
            window = torch.cat((state, x.unsqueeze(-1)), dim=-1)
            acc = (window.float() * w).sum(-1)
            new_state = window[..., 1:].contiguous()
        else:
            u, v, z = state.float().unbind(-1)
            acc = u * w[:, 0] + v * w[:, 1] + z * w[:, 2] + x.float() * w[:, 3]
            new_state = torch.cat((state[..., 1:], x.unsqueeze(-1)), dim=-1)
        if bias is not None:
            acc = acc + bias.float()
        return torch.nn.functional.silu(acc).to(x.dtype), new_state

    return run


def check(out, expected):
    import torch

    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected[0].dtype]
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

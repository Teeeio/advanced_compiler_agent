"""Mamba2FwdOp 单组完整前向。所有五个阶段均在调用内执行，返回 FP32 序列和末态。"""
if __package__:
    from . import chunk_scan
else:
    import chunk_scan

OP = "Mamba2FwdOp"
CASES = {
    f"mamba2-{label}{suffix}-{dtype}": dict(shape=[1, s, h, 64], dtype=dtype, bias=bias, initial=initial,
                                           chunk_len=256, state_size=128, backend="torch")
    for suffix, bias, initial in (("", False, False), ("-dt-bias", True, False),
                                  ("-init", False, True), ("-dt-bias-init", True, True))
    for label, s, h, dtype in (("2p7b", 2048, 80, "bfloat16"), ("1p3b", 8192, 64, "float16"))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, p = cfg["shape"]
    q, n = cfg["chunk_len"], cfg["state_size"]
    c = s // q
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Mamba2FwdCall 的原始张量顺序。不存在的可选参数不消耗随机数。
    x = torch.randn(b, s, h, p, generator=rng, device="cpu").to(dtype) * 0.1
    dt = torch.randn(b, s, h, generator=rng, device="cpu") * 0.5
    a = -torch.randn(h, generator=rng, device="cpu").abs()
    mat, proj = (torch.randn(b, s, 1, n, generator=rng, device="cpu").to(dtype) * 0.1 for _ in range(2))
    args = (x, dt, a, mat, proj)
    if cfg["bias"]:
        bias = torch.randn(h, generator=rng, device="cpu") * 0.1
        args += (bias,)
        dt = dt + bias
    if cfg["initial"]:
        state = torch.randn(b, h, p, n, generator=rng, device="cpu") * 0.1
        args += (state,)
    else:
        state = dt.new_zeros((b, h, p, n))

    # mamba2_fwd_ref。中间的 dt、CB 和块状态均保留 FP32，不能套用单算子低精度输出。
    steps = torch.nn.functional.softplus(dt).clamp_min(0.0).view(b, c, q, h).permute(0, 3, 1, 2)
    da = (steps * a.view(1, h, 1, 1)).cumsum(-1)
    left = proj.float().view(b, c, q, 1, n)
    right = mat.float().view(b, c, q, 1, n)
    cb = torch.einsum("bcqgn,bcsgn->bcgqs", left, right).tril()
    weight = ((da[..., -1:] - da).exp() * steps).permute(0, 2, 3, 1)
    values = x.float().view(b, c, q, h, p) * weight.unsqueeze(-1)
    heads = right[:, :, :, torch.zeros(h, dtype=torch.long, device="cpu")]
    blocks = torch.einsum("bcqhp,bcqhn->bchpn", values, heads)
    prev = []
    scale = da[..., -1].exp()
    for i in range(c):
        prev.append(state)
        state = scale[:, :, i, None, None] * state + blocks[:, i]
    y = chunk_scan.reference(x, cb, da, proj, torch.stack(prev, 1), steps)
    y.mamba_atol = 1e-2 if dtype == torch.float16 else 2e-2
    return args, (y, state)


def variants(case):
    return {name: f"完整五阶段，单组共享 B 和 C，末级扫描每次并行 {step} 个块"
            for name, step in chunk_scan.BLOCKS.items()}


def build(case, variant):
    import torch

    cfg = CASES[case]
    b, s, h, p = cfg["shape"]
    q, n = cfg["chunk_len"], cfg["state_size"]
    c = s // q
    step = chunk_scan.BLOCKS[variant]

    def run(x, dt, a, mat, proj, *extra):
        if cfg["bias"]:
            dt = dt + extra[0]
        state = extra[-1] if cfg["initial"] else dt.new_zeros((b, h, p, n))
        steps = torch.nn.functional.softplus(dt).clamp_min(0.0).view(b, c, q, h).permute(0, 3, 1, 2)
        da = (steps * a.view(1, h, 1, 1)).contiguous().cumsum(-1)
        right = mat.view(b * c, q, n).float()
        left = proj.view(b * c, q, n).float()
        cb = torch.bmm(left, right.transpose(1, 2)).tril().view(b, c, 1, q, q)
        weight = ((da[..., -1:] - da).exp() * steps).permute(0, 2, 3, 1)
        values = x.view(b, c, q, h, p).float() * weight.unsqueeze(-1)
        blocks = torch.bmm(values.view(b * c, q, h * p).transpose(1, 2), right).view(b, c, h, p, n)
        scale = da[..., -1].exp()
        prev = []
        for i in range(c):
            prev.append(state)
            state = state * scale[:, :, i, None, None] + blocks[:, i]
        y = chunk_scan.scan(x, cb, da, proj, torch.stack(prev, 1), steps, step)
        return y, state

    return run


def check(out, expected):
    import torch

    atol = expected[0].mamba_atol
    for actual, ref in zip(out[0].split(256, dim=1), expected[0].split(256, dim=1), strict=True):
        torch.testing.assert_close(actual, ref, rtol=1e-3, atol=atol)
    torch.testing.assert_close(out[1], expected[1], rtol=1e-3, atol=atol)

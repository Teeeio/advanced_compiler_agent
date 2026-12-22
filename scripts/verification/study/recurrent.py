"""SSDRecurrentFwdOp 单步预验。返回投影和新状态，连续计时始终读取同一初态。"""

OP = "SSDRecurrentFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[batch, heads, 64, 128], dtype=dtype, backend="torch")
    for label, batch, heads, dtypes in (
        ("mamba2-1p3b", 1, 64, ("float16", "bfloat16")),
        ("mamba2-2p7b", 8, 80, ("float16",)),
        ("mamba2-780m", 32, 48, ("float16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, h, p, n = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # SSDDecodeFwdCall 先物化所有张量，再将每个头的衰减率与步长展开为连续输入。
    a = torch.randn(h, p, n, dtype=torch.float32, generator=rng, device="cpu")
    dt = torch.randn(b, h, p, dtype=torch.float32, generator=rng, device="cpu")
    x, b_in, c_in = (torch.randn(shape, dtype=torch.float32, generator=rng, device="cpu").to(dtype) * 0.1
                     for shape in ((b, h, p), (b, 1, n), (b, 1, n)))
    state = torch.randn(b, h, p, n, dtype=torch.float32, generator=rng, device="cpu") * 0.1
    a = -a[:, :1, :1].abs().expand_as(a).contiguous()
    dt = (torch.rand(b, h, 1, dtype=torch.float32, generator=rng, device="cpu") * 0.1 + 0.01).expand_as(dt).contiguous()

    # workloads.mamba.ssd_decode_ref。用例均为单组，在各头上共享 B/C。
    head_idx = torch.arange(h, device="cpu") // h
    b_heads, c_heads = b_in.float()[:, head_idx], c_in.float()[:, head_idx]
    decay = torch.exp(dt[..., None] * a[None])
    update = dt[..., None] * x.float()[..., None] * b_heads[:, :, None, :]
    new_state = decay * state + update
    y = torch.einsum("bhpn,bhn->bhp", new_state, c_heads)
    return (a, dt, x, b_in, c_in, state), (y, new_state)


def variants(case):
    return {
        "torch_project_sum": "单组 SSD 单步更新后按状态维逐元素乘 C 求和",
        "torch_project_bmm": "单组 SSD 单步更新后合并头、通道，以批量矩阵乘法投影",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(a, dt, x, b_in, c_in, state):
        decay = (dt.unsqueeze(-1) * a).exp()
        update = (dt * x.float()).unsqueeze(-1) * b_in.float().unsqueeze(2)
        new_state = state * decay + update
        if variant == "torch_project_sum":
            y = (new_state * c_in.float().unsqueeze(2)).sum(-1)
        else:
            y = torch.bmm(new_state.flatten(1, 2), c_in.float().transpose(1, 2)).reshape_as(x)
        return y, new_state

    return run


def check(out, expected):
    import torch

    # SSDDecodeWorkload.verification 对投影和状态使用同一容差。
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

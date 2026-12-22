"""SSDChunkScanFwdOp 的四个单组用例。仅切分相互独立的块，保留完整的块内因果计算。"""

OP = "SSDChunkScanFwdOp"
CASES = {
    name: dict(shape=[b, c * 256, h, 64], dtype=dtype, chunk_len=256, state_size=128, backend="torch")
    for name, b, c, h, dtype in (
        ("780m-fp16", 1, 16, 48, "float16"),
        ("780m-bf16", 1, 16, 48, "bfloat16"),
        ("2p7b-bf16", 4, 8, 80, "bfloat16"),
        ("1p3b-fp16", 2, 128, 64, "float16"),
    )
}


def reference(x, cb, da, proj, prev, dt):
    """ssd_chunk_scan_fwd_ref 和 mamba2_fwd_ref 的第 5 步，按原顺序计算两项 einsum。"""
    import torch

    b, s, h, p = x.shape
    _, _, c, q = da.shape
    n = proj.shape[-1]
    out = torch.empty_like(x, dtype=torch.float32)
    upper = torch.ones(q, q, dtype=torch.bool, device="cpu").triu(1)
    heads = torch.zeros(h, dtype=torch.long, device="cpu")
    for start in range(0, c, 4):
        part = slice(start, start + 4)
        pos = slice(start * q, (start + 4) * q)
        d = da[:, :, part]
        values = x[:, pos].reshape(b, -1, q, h, p).float()
        ch = proj[:, pos].reshape(b, -1, q, 1, n).float()[:, :, :, heads]
        history = torch.einsum("bclhn,bchpn->bclhp", ch, prev[:, part])
        history = history * d.permute(0, 2, 3, 1).exp().unsqueeze(-1)
        decay = (d.unsqueeze(-1) - d.unsqueeze(-2)).exp().masked_fill(upper, 0.0)
        weights = cb[:, part].float()[:, :, heads] * decay.transpose(1, 2)
        weights = weights * dt[:, :, part].float().transpose(1, 2).unsqueeze(-2)
        diag = torch.einsum("bchls,bcshp->bclhp", weights, values)
        out[:, pos] = (history + diag).reshape(b, -1, h, p)
    return out


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, p = cfg["shape"]
    n, q = cfg["state_size"], cfg["chunk_len"]
    c = s // q
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    # SSDChunkScanFwdCall 先物化所有输入，再依次重设衰减和步长。
    x = torch.randn(b, s, h, p, generator=rng, device="cpu").to(dtype) * 0.1
    cb = torch.randn(b, c, 1, q, q, generator=rng, device="cpu").to(dtype) * 0.1
    torch.randn(b, h, c, q, generator=rng, device="cpu")
    proj = torch.randn(b, s, 1, n, generator=rng, device="cpu").to(dtype) * 0.1
    prev = torch.randn(b, c, h, p, n, generator=rng, device="cpu") * 0.1
    torch.randn(b, h, c, q, generator=rng, device="cpu")
    da = -torch.rand(b, h, c, q, generator=rng, device="cpu").cumsum(-1)
    dt = torch.rand(b, h, c, q, generator=rng, device="cpu").to(dtype) * 0.1 + 0.01
    args = x, cb, da, proj, prev, dt
    expected = reference(*args)
    # 两种 780m 输入的输出形状和精度完全相同，按输入记录原 verification 容差。
    expected.scan_atol = 1e-3 if dtype == torch.float16 else 2e-3
    return args, expected


BLOCKS = {"torch_scan4": 4, "torch_scan16": 16}


def variants(case):
    return {name: f"每次处理 {step} 个独立块，合并头与通道做历史投影，按头做块内因果矩阵乘"
            for name, step in BLOCKS.items()}


def scan(x, cb, da, proj, prev, dt, step):
    import torch

    b, s, h, p = x.shape
    _, _, c, q = da.shape
    n = proj.shape[-1]
    out = torch.empty_like(x, dtype=torch.float32)
    values = x.view(b * c, q, h, p)
    coeffs = cb.view(b * c, 1, q, q)
    proj = proj.view(b * c, q, n)
    prev = prev.view(b * c, h * p, n)
    decay = da.transpose(1, 2).reshape(b * c, h, q)
    steps = dt.transpose(1, 2).reshape(b * c, h, q)
    upper = torch.ones(q, q, device=x.device, dtype=torch.bool).triu(1)
    result = out.view(b * c, q, h, p)
    for start in range(0, b * c, step):
        part = slice(start, start + step)
        d = decay[part]
        history = torch.bmm(proj[part].float(), prev[part].transpose(1, 2)).view(-1, q, h, p)
        history = history * d.exp().transpose(1, 2).unsqueeze(-1)
        # 先屏蔽上三角，避免模拟长序列时在无效位置对大正数取指数。
        weight = (d.unsqueeze(-1) - d.unsqueeze(-2)).masked_fill(upper, -torch.inf).exp()
        weight = weight * coeffs[part].float() * steps[part].float().unsqueeze(-2)
        v = values[part].transpose(1, 2).reshape(-1, q, p).float()
        diag = torch.bmm(weight.reshape(-1, q, q), v).view(-1, h, q, p)
        result[part] = history + diag.transpose(1, 2)
    return out


def build(case, variant):
    step = BLOCKS[variant]
    return lambda *args: scan(*args, step)


def check(out, expected):
    import torch

    for actual, ref in zip(out.split(256, dim=1), expected.split(256, dim=1), strict=True):
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=expected.scan_atol)

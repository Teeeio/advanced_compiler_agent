"""SelectiveScanFwdOp。CPU 逐步参考，设备端按通道切分并以仿射前缀合并序列。"""
import math
from zlib import crc32

OP = "SelectiveScanFwdOp"
DEFAULT = ("D_in", "z", "delta_bias")
CASES = {
    f"{name}-{dtype}": dict(shape=[b, d, s], groups=g, state_size=n, dtype=dtype, extras=extras, backend="torch")
    for name, b, d, s, n, g, extras, dtypes in (
        ("mamba-2.8b-prefill", 1, 5120, 4096, 16, 1, DEFAULT, ("bfloat16", "float16")),
        ("mamba-2.8b-decode", 1, 5120, 1, 16, 1, DEFAULT + ("initial_states",), ("bfloat16",)),
        ("mamba-2.8b-decode-b64", 64, 5120, 1, 16, 1, DEFAULT + ("initial_states",), ("bfloat16",)),
        ("mamba-1.4b-prefill", 1, 4096, 4096, 16, 1, DEFAULT, ("bfloat16",)),
        ("mamba-130m-no-gate", 1, 1536, 4096, 16, 1, ("D_in", "delta_bias"), ("float32",)),
        ("mamba-2.8b-packed", 1, 5120, 4096, 16, 1, DEFAULT + ("seq_idx",), ("bfloat16",)),
        ("grouped-state", 8, 4096, 2048, 32, 8, DEFAULT, ("bfloat16",)),
        ("bare-scan", 4, 2048, 1024, 16, 1, ("z",), ("bfloat16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, d, s = cfg["shape"]
    g, n, extras = cfg["groups"], cfg["state_size"], cfg["extras"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # 按清单物化的顺序推进全局随机流。重采样的步长及初态使用原 workload 独立随机流。
    u = torch.randn(b, d, s, generator=rng, device="cpu").to(dtype)
    torch.randn(b, d, s, generator=rng, device="cpu")
    torch.randn(d, n, generator=rng, device="cpu")
    left, right = (torch.randn(b, g, n, s, generator=rng, device="cpu").to(dtype) for _ in range(2))
    if "D_in" in extras:
        torch.randn(d, generator=rng, device="cpu")
    z = torch.randn(b, d, s, generator=rng, device="cpu").to(dtype) if "z" in extras else None
    gen = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(b"SelectiveScanFwdCall:"))
    lo, hi = math.log(1e-3), math.log(1e-1)
    base = torch.exp(torch.rand(d, generator=gen, device="cpu") * (hi - lo) + lo)
    inverse = base + torch.log(-torch.expm1(-base))
    raw = 0.1 * torch.randn(b, d, s, generator=gen, device="cpu")
    bias = inverse if "delta_bias" in extras else None
    delta = (raw + inverse[:, None] if bias is None else raw).to(dtype)
    scale = 0.5 + torch.rand(d, 1, generator=gen, device="cpu")
    a = -torch.arange(1, n + 1, dtype=torch.float32, device="cpu")[None, :] * scale
    skip = 1.0 + 0.1 * torch.randn(d, generator=gen, device="cpu") if "D_in" in extras else None
    ids = None
    if "seq_idx" in extras:
        cuts = [0, s // 4, s * 31 // 50, s * 19 // 25, s]
        seq = [torch.full((end - start,), i, dtype=torch.int32, device="cpu")
               for i, (start, end) in enumerate(zip(cuts, cuts[1:]))]
        ids = torch.cat(seq).expand(b, s).contiguous()
    init = 0.5 * torch.randn(b, d, n, generator=gen, device="cpu") if "initial_states" in extras else None
    args = (u, delta, a, left, right) + tuple(x for x in (skip, z, bias, ids, init) if x is not None)

    # selective_scan_ref。分组广播等价于 repeat_interleave，不展开 [B,D,N,S] 的 B/C 副本。
    uf = u.float()
    dt = torch.nn.functional.softplus(delta.float() + (bias[:, None] if bias is not None else 0))
    state = init if init is not None else a.new_zeros((b, d, n))
    left, right = left.float(), right.float()
    y = a.new_empty((s, b, d))
    for i in range(s):
        if ids is not None and i:
            state = torch.where((ids[:, i] != ids[:, i - 1])[:, None, None], 0.0, state)
        weighted = dt[:, :, i] * uf[:, :, i]
        addition = weighted.view(b, g, d // g, 1) * left[:, :, None, :, i]
        state = (dt[:, :, i, None] * a).exp() * state + addition.view(b, d, n)
        y[i] = (state.view(b, g, d // g, n) * right[:, :, None, :, i]).sum(-1).view(b, d)
    y = y.permute(1, 2, 0).contiguous()
    if skip is not None:
        y = y + uf * skip[:, None]
    if z is not None:
        y = y * torch.nn.functional.silu(z.float())
    return args, (y.to(dtype), state)


def _prefix(factors, updates):
    """沿倒数第二维并行计算 H[t] = a[t] H[t-1] + u[t]，所有原规格长度均为 2 的幂。"""
    import torch

    *batch, count, n = updates.shape
    if count == 1:
        return updates
    x, y = updates.reshape(*batch, count // 2, 2, n).unbind(-2)
    a, b = factors.reshape(*batch, count // 2, 2, n).unbind(-2)
    odd = _prefix(a * b, x * b + y)
    even = x if count == 2 else torch.cat((x[..., :1, :], x[..., 1:, :] + a[..., 1:, :] * odd[..., :-1, :]), -2)
    return torch.stack((even, odd), dim=-2).view_as(updates)


def variants(case):
    if CASES[case]["shape"][-1] == 1:
        return {"torch_step": "单步按通道离散化，FP32 乘法与加法分别更新初态",
                "torch_step_addcmul": "单步离散化，以 addcmul 合并衰减和输入项"}
    return {"torch_scan_narrow": "较窄通道分片，二叉合并完整序列的仿射前缀",
            "torch_scan_wide": "加倍通道分片宽度，减少重复发射"}


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, d, s = cfg["shape"]
    g, n = cfg["groups"], cfg["state_size"]
    per = d // g
    width = (64 if g > 1 else 512) * (2 if variant == "torch_scan_wide" else 1)

    def run(u, delta, a, left, right, *extra):
        options = dict(zip(cfg["extras"], extra, strict=True))
        raw = delta.float()
        if "delta_bias" in options:
            raw = raw + options["delta_bias"][:, None]
        dt = torch.nn.functional.softplus(raw)
        uf = u.float()
        if s == 1:
            decay = (dt * a).exp()
            drive = dt * uf * left[:, 0, :, 0].float()[:, None, :]
            initial = options["initial_states"]
            state = torch.addcmul(drive, decay, initial) if variant == "torch_step_addcmul" else decay * initial + drive
            y = (state * right[:, 0, :, 0].float()[:, None, :]).sum(-1, keepdim=True)
        else:
            steps = dt.view(b, g, per, s)
            inputs = (dt * uf).view(b, g, per, s)
            rates = a.view(g, per, 1, n)
            left = left.float().transpose(-1, -2).unsqueeze(2)
            right = right.float().transpose(-1, -2).unsqueeze(2)
            if "seq_idx" in options:
                ids = options["seq_idx"]
                keep = torch.cat((ids[:, :1] == ids[:, :1], ids[:, 1:] == ids[:, :-1]), dim=-1)
            y = a.new_empty((b, g, per, s))
            state = a.new_empty((b, g, per, n))
            for start in range(0, per, width):
                part = slice(start, start + width)
                factors = (steps[:, :, part, :, None] * rates[:, part]).exp()
                if "seq_idx" in options:
                    factors = factors * keep[:, None, None, :, None]
                values = _prefix(factors, inputs[:, :, part, :, None] * left)
                y[:, :, part] = (values * right).sum(-1)
                state[:, :, part] = values[..., -1, :]
            y, state = y.view(b, d, s), state.view(b, d, n)
        if "D_in" in options:
            y = y + uf * options["D_in"][:, None]
        if "z" in options:
            y = y * torch.nn.functional.silu(options["z"].float())
        return y.to(u.dtype), state

    return run


def check(out, expected):
    import torch

    # WorkloadBase.verification 返回 Exact()，按各输出 dtype 采用 reference_tolerance。
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape or actual.dtype != ref.dtype:
            raise AssertionError("SelectiveScan shape or dtype mismatch")
        tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}[ref.dtype]
        for x, y in zip(actual.reshape(-1).split(1 << 20), ref.reshape(-1).split(1 << 20), strict=True):
            torch.testing.assert_close(x, y, atol=tol, rtol=tol, equal_nan=True)

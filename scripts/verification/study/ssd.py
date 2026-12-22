"""910B2C 框架对照。mamba.yaml 的 5 个 SSDChunkCumsumFwdOp 用例。"""

OP = "SSDChunkCumsumFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=shape, dtype=dtype, bias=bias, chunk_len=256, backend="torch")
    for label, shape, dtype, bias in (
        ("mamba2-780m", [1, 4096, 48], "float16", False),
        ("mamba2-1p3b", [8, 2048, 64], "bfloat16", False),
        ("mamba2-780m-dt-bias", [1, 4096, 48], "float16", True),
        ("mamba2-1p3b-dt-bias", [8, 2048, 64], "bfloat16", True),
        ("mamba2-2p7b", [2, 32768, 80], "float16", True),
    )
}


def inputs(case, seed):
    import torch

    # workloads.mamba.SSDChunkCumsumFwdCall 只对提供偏置的用例生成该张量。
    cfg = CASES[case]
    b, s, h = cfg["shape"]
    q = cfg["chunk_len"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dt = torch.randn(b, s, h, device="cpu", dtype=torch.float32, generator=rng)
    decay = -torch.randn(h, device="cpu", dtype=torch.float32, generator=rng).abs()
    args = (dt, decay)
    if cfg["bias"]:
        args += (torch.randn(h, device="cpu", dtype=torch.float32, generator=rng) * 0.5,)
    # 与 ssd_chunk_cumsum_fwd_ref 一致。先用 FP32 计算 dA，再按每 256 个位置重置前缀。
    values = torch.nn.functional.softplus(dt + args[2] if cfg["bias"] else dt)
    chunks = values.clamp(0.0, float("inf")).reshape(b, s // q, q, h)
    dt_out = chunks.permute(0, 3, 1, 2).contiguous().to(getattr(torch, cfg["dtype"]))
    prefix = (chunks * decay).cumsum(2).permute(0, 3, 1, 2).contiguous()
    return args, (dt_out, prefix)


def variants(case):
    return {
        "torch_scan_then_permute": "在序列分块轴上做 FP32 前缀和，再分别转换两个输出的布局",
        "torch_permute_then_scan": "先转换一次布局，再沿连续末轴做 FP32 前缀和",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])
    b, s, h = cfg["shape"]
    q = cfg["chunk_len"]

    def run(dt, decay, bias=None):
        x = torch.nn.functional.softplus(dt if bias is None else dt + bias).clamp_min(0.0)
        chunks = x.reshape(b, s // q, q, h)
        ordered = chunks.permute(0, 3, 1, 2).contiguous()
        if variant == "torch_scan_then_permute":
            prefix = (chunks * decay).cumsum(2).permute(0, 3, 1, 2).contiguous()
        else:
            prefix = (ordered * decay.view(1, h, 1, 1)).cumsum(-1)
        return ordered.to(dtype), prefix

    return run


def check(out, expected):
    import torch

    # workloads.numerics.reference_tolerance 对两个输出分别判定。
    dt, prefix = out
    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected[0].dtype]
    torch.testing.assert_close(dt, expected[0], rtol=tol, atol=tol)
    torch.testing.assert_close(prefix, expected[1], rtol=1e-5, atol=1e-5)

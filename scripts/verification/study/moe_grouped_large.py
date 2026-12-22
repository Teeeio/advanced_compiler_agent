"""DS-v3 的三项紧凑下投影。保留原 256 个专家、全部权重和输出类型。"""

if __package__:
    from . import moe_grouped
else:
    import moe_grouped

OP, variants = moe_grouped.OP, moe_grouped.variants
CASES = {
    f"ds-v3-{label}-down-bfloat16{suffix}": dict(
        shape=[256, 7168, 2048], other_shape=[p, 2048], dtype="bfloat16", out_dtype=out_dtype,
        backend="torch", large=True, chunks=8,
    )
    for label, p, suffix, out_dtype in (("decode", 4096, "", "bfloat16"), ("decode", 4096, "-float32", "float32"),
                                        ("prefill", 32768, "", "bfloat16"))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, n, _ = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    a, b = (torch.randn(shape, device="cpu", generator=rng).bfloat16().mul_(.02)
            for shape in (cfg["other_shape"], cfg["shape"]))
    # 三项均为 tight physical_psum，P 是 E 的整倍数，故无空洞和尾行。
    ends = torch.arange(1, e + 1, dtype=torch.int32) * (len(a) // e)
    out = torch.empty(len(a), n, dtype=getattr(torch, cfg["out_dtype"]))
    for i, rows in enumerate(a.chunk(e)):
        out.view(e, -1, n)[i] = rows.float() @ b[i].float().T
    return (a, b, ends), out


def build(case, variant):
    import torch

    cfg = CASES[case]
    e, n, k = cfg["shape"]
    p, chunks = cfg["other_shape"][0], cfg["chunks"]
    m = p // e
    dtype = getattr(torch, cfg["out_dtype"])

    def run(a, b, ends):
        pos = ends[:, None] - m + torch.arange(m, device=a.device, dtype=torch.int32)
        x = a.index_select(0, pos.flatten().long()).view(e, m, k)
        out = torch.empty(e, m, n, device=a.device, dtype=dtype)
        for rows, weights, dst in zip(x.chunk(chunks), b.chunk(chunks), out.chunk(chunks)):
            if variant == "torch_bmm_view":
                w = weights.float().transpose(1, 2)
            else:
                w = weights.transpose(1, 2).contiguous().float()
            dst.copy_(torch.bmm(rows.float(), w).to(dtype))
            del w
        return out.view(p, n)

    return run


def check(out, expected):
    import torch

    if expected.dtype == torch.float32:
        # MoEGroupedGemmWorkload 为显式 FP32 输出规定了更严的逐点容差。
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)
    else:
        moe_grouped.check(out, expected)

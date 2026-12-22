"""DS-v3 上投影。原 B 权重为 256×4096×7168，按 16 个专家一批计算。"""

if __package__:
    from .moe_grouped import OP, check, variants
else:
    from moe_grouped import OP, check, variants

CASES = {
    f"ds-v3-{label}-{dtype}": dict(
        shape=[256, 4096, 7168], other_shape=[p, 7168], dtype=dtype, backend="torch",
        activation=act, large=True, chunks=16,
    )
    for label, p, act, types in (
        ("decode-mlp-up", 4096, None, ("bfloat16", "float16")),
        ("prefill-mlp-up", 32768, None, ("bfloat16",)),
        ("decode-swiglu", 4096, "silu_and_mul", ("bfloat16",)),
        ("prefill-swiglu", 32768, "silu_and_mul", ("bfloat16",)),
    )
    for dtype in types
}


def sample(shape, dtype, gen, scale):
    import torch

    # 沿用 mla_decode_large 的 2^24 分段。所有形状及尾块均为 16 的整数倍。
    # 原清单先生成 FP32 正态值，舍入到存储精度后再缩放。整张量原样交给运行器。
    x = torch.empty(shape, dtype=dtype, device="cpu")
    for part in x.flatten().split(1 << 24):
        part.copy_(torch.randn(part.shape, generator=gen, device="cpu", dtype=torch.float32))
        part.mul_(scale)
    return x


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, width, _ = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = sample(cfg["other_shape"], dtype, gen, .02)
    b = sample(cfg["shape"], dtype, gen, .02)
    # 五项均为 tight physical_psum，P 整除 E 后每组有固定的 16 或 128 行。
    ends = torch.arange(1, e + 1, dtype=torch.int32) * (len(a) // e)
    n = width // 2 if cfg["activation"] else width
    out = torch.empty(len(a), n, dtype=dtype)
    for i, rows in enumerate(a.chunk(e)):
        result = rows.float() @ b[i].float().T
        if cfg["activation"]:
            # silu_and_mul 取前后半列，不是 GPT-OSS 的奇偶配对与限幅。
            gate, up = result.chunk(2, -1)
            result = torch.nn.functional.silu(gate) * up
        out.view(e, -1, n)[i] = result
    return (a, b, ends), out


def build(case, variant):
    import torch

    cfg = CASES[case]
    e, width, k = cfg["shape"]
    p, chunks = cfg["other_shape"][0], cfg["chunks"]
    m = p // e
    n = width // 2 if cfg["activation"] else width

    def run(a, b, ends):
        pos = ends[:, None] - m + torch.arange(m, device=a.device, dtype=torch.int32)
        x = a.index_select(0, pos.flatten().long()).view(e, m, k)
        out = a.new_empty((e, m, n))
        # 每批权重 896 MiB。转 FP32 后为 1.75 GiB，不物化整份 FP32 权重。
        for rows, weights, dst in zip(x.chunk(chunks), b.chunk(chunks), out.chunk(chunks)):
            if variant == "torch_bmm_view":
                w = weights.float().transpose(1, 2)
            else:
                w = weights.transpose(1, 2).contiguous().float()
            y = torch.bmm(rows.float(), w)
            del w
            if cfg["activation"]:
                gate, up = y.chunk(2, -1)
                y = torch.nn.functional.silu(gate) * up
            dst.copy_(y.to(a.dtype))
        return out.view(p, n)

    return run

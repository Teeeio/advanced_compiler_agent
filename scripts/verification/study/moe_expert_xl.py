"""DeepSeek-V3 的紧凑专家 MLP。完整保留 256 个专家的门控和下投影权重。"""
if __package__:
    from . import moe_expert_more as expert
    from .moe_grouped_up import sample
else:
    import moe_expert_more as expert
    from moe_grouped_up import sample


OP, variants, check = expert.OP, expert.variants, expert.check
CASES = {
    f"ds-v3-{label}-{suffix}": dict(
        shape=[256, 4096, 7168], other_shape=[p, 7168], dtype=dtype,
        backend="torch", large=True, chunks=16, bias=False,
    )
    for label, p in (("decode", 4096), ("prefill", 32768))
    for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, width, h = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = sample(cfg["other_shape"], dtype, gen, .02)
    gu = sample(cfg["shape"], dtype, gen, .02)
    down = sample((e, h, width // 2), dtype, gen, .02)
    # tight physical_psum 的 P 均整除 E。先将激活舍入到存储精度，再做第二段投影。
    ends = torch.arange(1, e + 1, dtype=torch.int32) * (len(x) // e)
    out = torch.empty_like(x)
    for i, rows in enumerate(x.chunk(e)):
        out.view(e, -1, h)[i] = expert.reference(rows, gu, down, (), i, rounded=True)
    return (x, gu, down, ends), out


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    e, _, h = cfg["shape"]
    m, chunks = cfg["other_shape"][0] // e, cfg["chunks"]

    def run(x, gu, down, ends):
        out = torch.empty_like(x)
        offset = torch.arange(m, device=x.device, dtype=torch.int32)
        # 每批 16 个专家，门控权重转 FP32 后仅 1.75 GiB。输入行按真实物理前缀提取。
        for end, up, w, dst in zip(ends.chunk(chunks), gu.chunk(chunks), down.chunk(chunks),
                                   out.view(e, m, h).chunk(chunks)):
            pos = end[:, None] - m + offset
            rows = x.index_select(0, pos.flatten().long()).view(-1, m, h)
            dst.copy_(expert.project(rows, up, w, (), variant, rounded=True))
        return out

    return run

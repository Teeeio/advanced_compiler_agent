"""FusedMoEExpertsFwdOp。保留每个 token 的原始 K 个专家，分块上限不裁剪路由。"""
import random
from zlib import crc32

if __package__:
    from . import moe_expert_more as expert
    from .moe_fused_experts import OP, check, variants
else:
    import moe_expert_more as expert
    from moe_fused_experts import OP, check, variants


CASES = {
    f"qwen3-235b-{label}-{dtype}": dict(shape=[128, 3072, 4096], other_shape=[t, 4096], k=8,
                                         dtype=dtype, backend="torch", large=True, chunks=8, bias=False)
    for label, t in (("decode", 512), ("prefill", 4096))
    for dtype in ("float16", "bfloat16")
}
for label, tokens in (("decode", 64), ("prefill", 4096)):
    CASES[f"gpt-oss-120b-{label}-bfloat16"] = dict(shape=[128, 5760, 2880], other_shape=[tokens, 2880], k=4,
                                                  dtype="bfloat16", backend="torch", large=True, chunks=8, bias=True)


def reference(x, gu, down, weights, ids, bias):
    import torch

    out = torch.zeros_like(x, dtype=torch.float32)
    for i in range(len(gu)):
        token, rank = (ids == i).nonzero(as_tuple=True)
        if token.numel():
            z = expert.reference(x[token], gu, down, bias, i, rounded=False)
            out.index_add_(0, token, z * weights[token, rank, None])
    return out.to(x.dtype)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, k, t = cfg["shape"][0], cfg["k"], cfg["other_shape"][0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 只写输出在原清单中也消耗一份随机数。本对照在计时内创建输出，不测试原地写入。
    torch.randn(cfg["other_shape"], generator=gen, device="cpu")
    x = torch.randn(cfg["other_shape"], generator=gen, device="cpu").to(getattr(torch, cfg["dtype"])).mul_(.1)
    gu, down = expert.weights(cfg, gen)
    weights = torch.randn(t, k, generator=gen, device="cpu").softmax(-1)
    rng = random.Random(1235 ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(e), k) for _ in range(t)], dtype=torch.int32)
    bias = expert.biases(cfg, gen, x, gu, down, routed=True)
    return (x, gu, down, weights, ids, *bias), reference(x, gu, down, weights, ids, bias)


def route(x, gu, down, weights, ids, bias, variant, chunks):
    import torch

    # 沿用 moe_fused_experts 的固定块布局。总路由数恰为 e*m，另预留每专家一个尾块。
    e, h = len(gu), x.shape[1]
    flat = ids.flatten()
    r, m = flat.numel(), flat.numel() // e
    rank = torch.arange(r, device=x.device, dtype=torch.int32)
    experts = torch.arange(e, device=x.device, dtype=torch.int32)
    counts = (experts[:, None] == flat).sum(1, dtype=torch.int32)
    sizes = (counts + m - 1) // m
    ends = sizes.cumsum(0, dtype=torch.int32)
    starts = ends - sizes
    offsets = counts.cumsum(0, dtype=torch.int32) - counts
    block = torch.arange(2 * e, device=x.device, dtype=torch.int32)
    owner = (block[:, None] >= ends).sum(1).clamp_max(e - 1)
    order = torch.argsort(flat * r + rank)
    first = offsets[owner] + (block - starts[owner]) * m
    slots = first[:, None] + torch.arange(m, device=x.device, dtype=torch.int32)
    tokens = order[slots.clamp_max(r - 1).long()] // ids.shape[1]
    packed = x.index_select(0, tokens.flatten()).view(2 * e, m, h)
    results = []
    for rows, idx in zip(packed.chunk(chunks), owner.chunk(chunks)):
        selected = tuple(v.index_select(0, idx) for v in bias)
        results.append(expert.project(rows, gu.index_select(0, idx), down.index_select(0, idx),
                                      selected, variant, rounded=False))
    # 逆置换只读取真实槽，空专家、不满块和尾部填充均不贡献权重。
    pos = starts * m - offsets
    packed_ids = rank + pos[flat[order].long()]
    inverse = torch.empty_like(rank).scatter_(0, order, packed_ids)
    routed = torch.cat(results).view(-1, h).index_select(0, inverse.long())
    return (routed.view(*ids.shape, h) * weights.unsqueeze(-1)).sum(1).to(x.dtype)


def build(case, variant):
    def run(x, gu, down, weights, ids, *bias):
        return route(x, gu, down, weights, ids, bias, variant, CASES[case]["chunks"])

    return run

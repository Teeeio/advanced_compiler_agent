"""DeepSeek-V3 融合专家。保留只写输出，完整处理每行 8 路及未满块。"""
import random
from zlib import crc32

if __package__:
    from . import moe_fused_experts_more as routed
    from .moe_grouped_up import sample
else:
    import moe_fused_experts_more as routed
    from moe_grouped_up import sample


OP, variants, check = routed.OP, routed.variants, routed.check
OUT_INDEX = 0
CASES = {
    f"ds-v3-{label}-{dtype}": dict(
        shape=[256, 4096, 7168], other_shape=[t, 7168], k=8, dtype=dtype,
        backend="torch", large=True, chunks=32, bias=False,
    )
    for label, t in (("decode", 512), ("prefill", 4096))
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, width, h = cfg["shape"]
    k, t = cfg["k"], cfg["other_shape"][0]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # MoEExpertsWorkload 先物化只写输出。路由编号使用清单独立的固定随机流。
    output = sample(cfg["other_shape"], dtype, gen, 1.)
    x = sample(cfg["other_shape"], dtype, gen, .1)
    gu = sample(cfg["shape"], dtype, gen, .02)
    down = sample((e, h, width // 2), dtype, gen, .02)
    weights = torch.randn(t, k, generator=gen).softmax(-1)
    rng = random.Random(1235 ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(e), k) for _ in range(t)], dtype=torch.int32)
    ref = routed.reference(x, gu, down, weights, ids, ())

    # 原 gate-up-swapped 负例。按专家交换两半，避免另建 14 GiB 权重副本。
    wrong = torch.zeros_like(x, dtype=torch.float32)
    for i in range(e):
        token, rank = (ids == i).nonzero(as_tuple=True)
        if token.numel():
            gate, up = gu[i].chunk(2)
            swapped = torch.cat((up, gate)).unsqueeze(0)
            z = routed.expert.reference(x[token], swapped, down[i:i + 1], (), 0, rounded=False)
            wrong.index_add_(0, token, z * weights[token, rank, None])
    a, b = wrong.to(dtype).double(), ref.double()
    if (a - b).square().sum() <= 1e-4 * (a.square().sum() + b.square().sum()):
        raise AssertionError("gate/up swap did not exceed the MoE energy bound")
    return (output, x, gu, down, weights, ids), ref


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    return projection(variant, CASES[case]["chunks"])


def projection(variant, chunks):
    import torch

    def run(output, x, gu, down, weights, ids):
        # 复用 moe_fused_experts_more.route 的 2E 块布置。按块取输入并写 FP32 中间结果，
        # 逆置换和归约分段写回 output，不分配另一份存储精度输出。
        e, h, k = len(gu), x.shape[1], ids.shape[1]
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
        tokens = order[slots.clamp_max(r - 1).long()] // k
        result = torch.empty(2 * e, m, h, dtype=torch.float32, device=x.device)
        for pos, idx, dst in zip(tokens.chunk(chunks), owner.chunk(chunks), result.chunk(chunks)):
            rows = x.index_select(0, pos.flatten()).view(-1, m, h)
            dst.copy_(routed.expert.project(rows, gu.index_select(0, idx), down.index_select(0, idx),
                                            (), variant, rounded=False))
        # 只读取真实路由槽。按原 K 维顺序累加后，最后一次写入才舍入。
        packed_ids = rank + (starts * m - offsets)[flat[order].long()]
        inverse = torch.empty_like(rank).scatter_(0, order, packed_ids).view_as(ids)
        for pos, scale, dst in zip(inverse.split(512), weights.split(512), output.split(512)):
            rows = result.view(-1, h).index_select(0, pos.flatten().long()).view(-1, k, h)
            dst.copy_((rows * scale.unsqueeze(-1)).sum(1))
        return output

    return run

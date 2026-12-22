"""MoEPermuteAlignFwdOp 框架对照。75 使用原清单，193 用相同分布独立复验。"""
import random
from zlib import crc32

OP = "MoEPermuteAlignFwdOp"
CASES = {
    f"{label}-t{tokens}-int32": dict(shape=[tokens, 8], experts=experts, block=64,
                                     dtype="int32", backend="torch")
    for label, experts in (("kimi-k2", 384), ("ds-v3", 256), ("qwen3-235b", 128))
    for tokens in (1, 32, 512, 4096)
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    tokens, k = cfg["shape"]
    experts, block = cfg["experts"], cfg["block"]
    # 初筛完整复现 WORKLOAD_SEED=1235，复验只更换私有流的种子，仍按行无放回抽取。
    rng = random.Random((1235 if seed == 75 else seed) ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(experts), k) for _ in range(tokens)], device="cpu", dtype=torch.int32)
    # 独立按桶构建 ref_permute_align 的稳定输出，末尾保留清单定义的容量。
    groups = [[] for _ in range(experts)]
    for i, expert in enumerate(ids.flatten().tolist()):
        groups[expert].append(i)
    n = ids.numel()
    capacity = n + (experts + 1) * (block - 1)
    sorted_ids = torch.full((capacity,), n, device="cpu", dtype=torch.int32)
    owners = torch.full(((capacity + block - 1) // block,), experts, device="cpu", dtype=torch.int32)
    start = 0
    for expert, group in enumerate(groups):
        if group:
            end = start + (len(group) + block - 1) // block * block
            sorted_ids[start:start + len(group)] = torch.tensor(group, device="cpu", dtype=torch.int32)
            owners[start // block:end // block] = expert
            start = end
    return (ids,), (sorted_ids, owners, torch.tensor([start], device="cpu", dtype=torch.int32))


def variants(case):
    return {
        "torch_count_compare": "广播比较统计专家路由数，再按块对齐",
        "torch_count_scatter": "用 int32 scatter_add 统计专家路由数，再按块对齐",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    experts, block = cfg["experts"], cfg["block"]

    def run(ids):
        flat = ids.flatten()
        n = flat.numel()
        capacity = n + (experts + 1) * (block - 1)
        if variant == "torch_count_compare":
            all_ids = torch.arange(experts, device=ids.device, dtype=torch.int32)
            counts = (all_ids[:, None] == flat[None, :]).sum(1, dtype=torch.int32)
        else:
            counts = flat.new_zeros((experts,)).scatter_add_(0, flat.long(), torch.ones_like(flat))
        padded = (counts + block - 1) // block * block
        ends = padded.cumsum(0, dtype=torch.int32)
        skipped = padded - counts
        starts = skipped.cumsum(0, dtype=torch.int32) - skipped
        route = torch.arange(n, device=ids.device, dtype=torch.int32)
        order = torch.argsort(flat * n + route)
        slots = route + starts[flat[order].long()]
        sorted_ids = ids.new_full((capacity,), n).scatter_(0, slots.long(), order.int())
        offsets = torch.arange(0, capacity, block, device=ids.device, dtype=torch.int32)
        owners = (ends[:, None] <= offsets[None, :]).sum(0, dtype=torch.int32)
        return sorted_ids, owners, ends[-1:]

    return run


def check(out, expected):
    import torch

    # 额外约定稳定路由次序和统一哨兵，精确对比含尾部在内的三个输出。
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

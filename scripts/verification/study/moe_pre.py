"""MoEPrePermuteFwdOp 框架对照。紧凑分组，输出每个专家的排他结束位置和逆索引。"""
import random
from zlib import crc32

OP = "MoEPrePermuteFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[tokens, hidden], k=k, experts=experts, dtype=dtype, backend="torch")
    for label, tokens, hidden, k, experts, types in (
        ("decode-t32", 32, 128, 2, 4, ("float16", "bfloat16")),
        ("prefill-t512", 512, 128, 2, 4, ("float16", "bfloat16")),
        ("ds-v3-ep8-t100", 100, 7168, 8, 32, ("float16", "bfloat16")),
        ("qwen3-30b-ep8-b1", 1, 2048, 8, 16, ("bfloat16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["shape"], device="cpu", generator=gen).to(getattr(torch, cfg["dtype"]))
    rng = random.Random(1235 ^ crc32(f"{OP}:local_expert_ids".encode()))
    ids = torch.tensor([rng.sample(range(cfg["experts"]), cfg["k"]) for _ in range(len(x))],
                       dtype=torch.int32, device="cpu")
    flat = ids.flatten().long()
    order = torch.argsort(flat, stable=True)
    ends = torch.bincount(flat, minlength=cfg["experts"]).cumsum(0).int()
    inverse = torch.empty_like(order, dtype=torch.int32)
    inverse[order] = torch.arange(order.numel(), device="cpu", dtype=torch.int32)
    return (x, ids), (x[order // cfg["k"]], ends, inverse)


def variants(case):
    return {
        "torch_advanced": "按专家和路由编号排序，高级索引复制输入行",
        "torch_index_select": "按相同路由顺序用 index_select 复制输入行",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    experts = CASES[case]["experts"]

    def run(x, ids):
        flat = ids.flatten()
        route = torch.arange(flat.numel(), device=ids.device, dtype=torch.int32)
        order = torch.argsort(flat * flat.numel() + route)
        owners = torch.arange(experts, device=ids.device, dtype=torch.int32)
        ends = (flat[None, :] <= owners[:, None]).sum(1, dtype=torch.int32)
        inverse = torch.empty_like(flat).scatter_(0, order, route)
        rows = order // ids.shape[1]
        grouped = x[rows] if variant == "torch_advanced" else torch.index_select(x, 0, rows)
        return grouped, ends, inverse

    return run


def check(out, expected):
    import torch

    # 两个方案均承诺同专家内按原始路由排序，逐元素精确核对三项。
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

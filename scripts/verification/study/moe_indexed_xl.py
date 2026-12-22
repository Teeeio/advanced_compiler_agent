"""DS-V3 IndexedExpertMLPFwdOp。保留 21 GiB 专家权重、原始路由与原地写出。"""
import random
from zlib import crc32

if __package__:
    from .moe_grouped_up import sample
    from .moe_indexed import OP, variants, check
else:
    from moe_grouped_up import sample
    from moe_indexed import OP, variants, check


OUT_INDEX = 0
CASES = {
    f"ds-v3-t{t}-{dtype}": dict(shape=[256, 4096, 7168], other_shape=[t, 7168],
                                 k=8, dtype=dtype, backend="torch", large=True, chunks=max(1, t // 2))
    for t in (1, 32, 64)
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, width, h = cfg["shape"]
    t, k = cfg["other_shape"][0], cfg["k"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 清单首先物化只写缓冲。两份完整权重按 2^24 个 FP32 随机值一段生成。
    output = torch.randn(t, h, generator=gen, device="cpu").to(dtype)
    x = sample(cfg["other_shape"], dtype, gen, .1)
    gu = sample(cfg["shape"], dtype, gen, .02)
    down = sample((e, h, width // 2), dtype, gen, .02)
    weights = torch.randn(t, k, generator=gen, device="cpu").softmax(-1)
    rng = random.Random(1235 ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(e), k) for _ in range(t)], dtype=torch.int32)

    # 与原 ref_routed_experts 一致，按专家升序用 FP32 累加，最后只舍入一次。
    # gate-up-swapped 负对照在投影后交换两半，避免再复制整份 14 GiB 权重。
    expected = torch.zeros(t, h, dtype=torch.float32)
    swapped = torch.zeros_like(expected)
    for i in range(e):
        rows, ranks = (ids == i).nonzero(as_tuple=True)
        if rows.numel():
            gate, up = (x[rows].float() @ gu[i].float().T).chunk(2, -1)
            proj = down[i].float().T
            w = weights[rows, ranks, None]
            for dst, g, u in ((expected, gate, up), (swapped, up, gate)):
                dst.index_add_(0, rows, ((torch.nn.functional.silu(g) * u) @ proj) * w)
    expected = expected.to(dtype)
    try:
        check(swapped.to(dtype), expected)
    except AssertionError:
        return (output, x, gu, down, weights, ids), expected
    raise AssertionError("gate-up-swapped control was accepted")


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    chunks = CASES[case]["chunks"]

    def run(output, x, gu, down, weights, ids):
        # 每块最多两行、16 条真实路由。FP32 门控和上投影合计最多 1.75 GiB。
        for dst, tokens, w, selected in zip(*(v.chunk(chunks) for v in (output, x, weights, ids)), strict=True):
            idx = selected.flatten().long()
            rows = tokens.float().repeat_interleave(ids.shape[1], dim=0).unsqueeze(1)
            block = gu.index_select(0, idx)
            if variant == "torch_bmm_stacked":
                gate, up = torch.bmm(rows, block.float().transpose(1, 2)).chunk(2, -1)
            else:
                gate, up = (torch.bmm(rows, part.float().transpose(1, 2)) for part in block.chunk(2, 1))
            del block
            act = torch.nn.functional.silu(gate) * up
            proj = down.index_select(0, idx).float().transpose(1, 2)
            routed = torch.bmm(act, proj).view(*selected.shape, x.shape[1])
            del proj
            dst.copy_((routed * w.unsqueeze(-1)).sum(1).to(x.dtype))
        return output

    return run

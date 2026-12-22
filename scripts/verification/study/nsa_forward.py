"""NSAVarlenFwdOp 的双种子框架对照。保留原清单的抽块、计数和分段规则。"""
import random
from itertools import accumulate
from zlib import crc32

OP = "NSAVarlenFwdOp"
CASES = {
    label + "-" + dtype: dict(shape=[sum(lengths), h, d], other_shape=[sum(lengths), kv, d],
                               lengths=lengths, selected=sel, causal=causal, block=32, scale=scale,
                               dtype=dtype, backend="torch", chunks=1 if sel == 1 else 4)
    for label, lengths, h, kv, d, sel, causal, scale, dtype in (
        ("prefill-4x2k", [2048]*4, 16, 1, 64, 1, True, .1, "float16"),
        ("prefill-2x4k", [4096]*2, 16, 1, 64, 4, True, .1, "float16"),
        ("prefill-noncausal-2x4k", [4000, 4190], 16, 1, 64, 4, False, .1, "float16"),
        ("prefill-ragged", [257, 767], 32, 2, 128, 8, True, .08838834764831845, "bfloat16"),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    sel, bs = cfg["selected"], cfg["block"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(shape, generator=gen, device="cpu").to(getattr(torch, cfg["dtype"]))
               for shape in (cfg["shape"], cfg["other_shape"], cfg["other_shape"]))
    # CallWorkload 为两个元数据字段分配固定且相互独立的生成器。非因果行也用此抽块范围。
    pick = random.Random(1235 ^ crc32(f"{OP}:block_indices".encode()))
    count = random.Random(1235 ^ crc32(f"{OP}:block_counts".encode()))
    tokens = [[i, j] for i, n in enumerate(cfg["lengths"]) for j in range(n)]
    blocks = []
    for _, j in tokens:
        visible = max((j + bs - 1) // bs, 1)
        size = min(visible, sel)
        blocks.append([sorted(pick.sample(range(visible), size)) + [t] * (sel - size) for _ in range(kv)])
    counts = [[count.randint(1, sel) for _ in range(kv)] for _ in range(t)]
    offsets = list(accumulate(cfg["lengths"], initial=0))
    ids, num, bounds, indices = (torch.tensor(x, dtype=torch.int32, device="cpu")
                                 for x in (blocks, counts, offsets, tokens))

    # 与 TileOPs 的分组参考相同，只分查询行。避免将 K、V 按 16 个查询头复制。
    out = torch.empty_like(q)
    head = torch.arange(kv, device="cpu").view(1, kv, 1)
    slots = torch.arange(bs * sel, device="cpu") // bs
    for start, end in zip(offsets, offsets[1:]):
        for lo in range(start, end, 128):
            hi = min(lo + 128, end)
            pos = ids[lo:hi].long().unsqueeze(-1) * bs + torch.arange(bs, device="cpu")
            pos = pos.flatten(2)
            src = pos.clamp(0, end - start - 1) + start
            limit = torch.arange(lo - start, hi - start, device="cpu")[:, None, None]
            beyond = pos > limit if cfg["causal"] else pos >= end - start
            dead = beyond | (slots >= num[lo:hi, :, None])
            query = q[lo:hi].float().view(hi - lo, kv, h // kv, d)
            scores = torch.einsum("thgd,thnd->thgn", query * cfg["scale"], k[src, head].float())
            weights = scores.masked_fill(dead.unsqueeze(2), -torch.inf).softmax(-1).nan_to_num(0.)
            values = torch.einsum("thgn,thnd->thgd", weights, v[src, head].float())
            out[lo:hi] = values.reshape(hi - lo, h, d)
    return (q, k, v, ids, num, bounds, indices), out


def variants(case):
    return {
        "torch_softmax": "按请求和 KV 头收集选中块，FP32 softmax 后乘 V",
        "torch_late_div": "使用相同的块和掩码，减去最大值后先乘 V 再除以权重和",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    t, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    bs, n = cfg["block"], cfg["block"] * cfg["selected"]
    step = (t + cfg["chunks"] - 1) // cfg["chunks"]

    def run(q, k, v, ids, num, offsets, tokens):
        lane = torch.arange(bs, device=q.device, dtype=torch.int32)
        slot = torch.arange(n, device=q.device, dtype=torch.int32) // bs
        head = torch.arange(kv, device=q.device, dtype=torch.int32).view(1, kv, 1)
        out = torch.empty_like(q)
        for lo in range(0, t, step):
            rows = slice(lo, lo + step)
            request = tokens[rows, 0].long()
            start = offsets[request]
            length = offsets[request + 1] - start
            limit = tokens[rows, 1] + 1 if cfg["causal"] else length
            pos = (ids[rows].unsqueeze(-1) * bs + lane).flatten(2)
            valid = (pos < limit[:, None, None]) & (slot < num[rows, :, None])
            src = start[:, None, None] + torch.where(valid, pos, 0)
            idx = (src * kv + head).flatten().long()
            query = q[rows].float().reshape(-1, h // kv, d) * cfg["scale"]
            key = k.view(-1, d).index_select(0, idx).view(-1, n, d).float()
            scores = torch.bmm(query, key.transpose(1, 2))
            del key
            mask = valid.view(-1, 1, n)
            scores.masked_fill_(~mask, -torch.inf)
            # 没有可见键时输出全零，避免产生 -inf - -inf 或 0/0。
            scores.masked_fill_(~mask.any(-1, keepdim=True), 0.)
            value = v.view(-1, d).index_select(0, idx).view(-1, n, d).float()
            if variant == "torch_softmax":
                result = torch.bmm(scores.softmax(-1).masked_fill_(~mask, 0.), value)
            else:
                weights = (scores - scores.amax(-1, keepdim=True)).exp().masked_fill_(~mask, 0.)
                result = torch.bmm(weights, value) / weights.sum(-1, keepdim=True).clamp_min_(1.)
            out[rows] = result.reshape(-1, h, d).to(q.dtype)
            del value
        return out

    return run


def check(out, expected):
    import torch

    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected.dtype]
    if out.shape != expected.shape:
        raise AssertionError("NSA output shape")
    for got, ref in zip(out.flatten().split(1 << 20), expected.flatten().split(1 << 20), strict=True):
        torch.testing.assert_close(got, ref, atol=tol, rtol=tol, equal_nan=True)

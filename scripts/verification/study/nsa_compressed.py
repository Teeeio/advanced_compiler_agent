"""NSACompressedVarlenFwdOp 的双种子框架对照。只统计完整结束的块，同时返回 O 和 LSE。"""
from itertools import accumulate

OP = "NSACompressedVarlenFwdOp"
CASES = {
    label + "-" + dtype: dict(shape=[sum(lengths), 32, 128], other_shape=[c, 2, 128],
                               lengths=lengths, block=32, scale=.08838834764831845,
                               dtype=dtype, backend="torch")
    for label, lengths, c, dtype in (
        ("prefill-8x1k", [1024]*8, 256, "float16"),
        ("prefill-4x1k", [1024]*4, 128, "float16"),
        ("prefill-ragged", [257, 767], 33, "bfloat16"),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    lengths, bs = cfg["lengths"], cfg["block"]
    t, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(shape, generator=gen, device="cpu").to(getattr(torch, cfg["dtype"]))
               for shape in (cfg["shape"], cfg["other_shape"], cfg["other_shape"]))
    offsets = list(accumulate(lengths, initial=0))
    chunks = list(accumulate(((n + bs - 1) // bs for n in lengths), initial=0))
    tokens = [[i, j] for i, n in enumerate(lengths) for j in range(n)]
    meta = tuple(torch.tensor(x, dtype=torch.int32, device="cpu") for x in (offsets, chunks, tokens))
    out = torch.zeros_like(q)
    lse = torch.zeros(t, h, dtype=q.dtype, device="cpu")
    for i, length in enumerate(lengths):
        # 跳过前 bs-1 个全零结果。尾部未结束的块占一行存储，但不参加注意力。
        count = length // bs
        if not count:
            continue
        rows = slice(offsets[i] + bs - 1, offsets[i+1])
        span = slice(chunks[i], chunks[i] + count)
        query = q[rows].float().view(-1, kv, h // kv, d)
        scores = torch.einsum("thgd,nhd->thgn", query, k[span].float()) * cfg["scale"]
        closed = torch.arange(bs, length + 1, device="cpu") // bs
        scores.masked_fill_(torch.arange(count, device="cpu") >= closed[:, None, None, None], -torch.inf)
        peak = scores.amax(-1, keepdim=True)
        weights = (scores - peak).exp()
        total = weights.sum(-1, keepdim=True)
        y = torch.einsum("thgn,nhd->thgd", weights / total, v[span].float())
        out[rows] = y.reshape(-1, h, d)
        lse[rows] = (peak + total.log()).reshape(-1, h)
    return (q, k, v, *meta), (out, lse)


def variants(case):
    return {
        "torch_softmax": "按请求分组，FP32 softmax 乘 V，另算 logsumexp",
        "torch_shared_exp": "按请求分组，复用指数和行和计算输出与 logsumexp",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    t, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    length, bs = max(cfg["lengths"]), cfg["block"]
    groups, count = h // kv, length // bs

    def run(q, k, v, offsets, chunks, tokens):
        # 按最长请求批处理，填充行只使用本请求末行，输出再按原 token 索引取回。
        pos = torch.arange(length, device=q.device, dtype=torch.int32)
        slot = torch.arange(count, device=q.device, dtype=torch.int32)
        rows = torch.minimum(offsets[:-1, None] + pos, offsets[1:, None] - 1)
        src = torch.minimum(chunks[:-1, None] + slot, chunks[1:, None] - 1)
        query = q.index_select(0, rows.flatten().long()).view(-1, length, kv, groups, d)
        query = query.transpose(1, 2).reshape(-1, length * groups, d).float()
        idx = src.flatten().long()
        key, value = (x.index_select(0, idx).view(-1, count, kv, d).transpose(1, 2)
                      .reshape(-1, count, d).float() for x in (k, v))
        scores = torch.bmm(query, key.transpose(1, 2)).mul_(cfg["scale"])
        del query
        scores = scores.view(-1, length, groups, count)
        closed = (pos + 1) // bs
        attends = (closed > 0).view(1, length, 1, 1)
        scores.masked_fill_(slot >= closed[:, None, None], -torch.inf)
        scores.masked_fill_(~attends, 0.)
        if variant == "torch_softmax":
            weights = scores.softmax(-1)
            lse = scores.logsumexp(-1, keepdim=True)
        else:
            peak = scores.amax(-1, keepdim=True)
            exp = (scores - peak).exp()
            total = exp.sum(-1, keepdim=True)
            weights, lse = exp / total, peak + total.log()
        weights.masked_fill_(~attends, 0.)
        lse.masked_fill_(~attends, 0.)
        y = torch.bmm(weights.flatten(1, 2), value).to(q.dtype)
        y = y.view(-1, kv, length, groups, d).transpose(1, 2).reshape(-1, h, d)
        lse = lse.to(q.dtype).view(-1, kv, length, groups).transpose(1, 2).reshape(-1, h)
        restore = (tokens[:, 0] * length + tokens[:, 1]).long()
        return y.index_select(0, restore), lse.index_select(0, restore)

    return run


def check(out, expected):
    import torch

    # 原参考逐元素核对两个输出，LSE 与 Q 使用相同精度。
    tol = {torch.float16: (4e-3, 1e-5), torch.bfloat16: (1.6e-2, 1.6e-2)}
    for got, ref in zip(out, expected, strict=True):
        if got.shape != ref.shape:
            raise AssertionError("NSA compressed output shape")
        atol, rtol = tol[ref.dtype]
        for a, b in zip(got.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol, equal_nan=True)

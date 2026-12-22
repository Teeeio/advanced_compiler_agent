"""NSA 分块选择。用原始 FP32 重要性按位检查所选分数，允许等分块互换。"""
from itertools import accumulate

OP = "NSATopKVarlenFwdOp"
CASES = {
    label + "-" + dtype: dict(shape=[sum(lengths), h, d], other_shape=[c, 2, d], lengths=lengths,
                               block=bs, selected=sel, scale=scale, dtype=dtype, backend="torch")
    for label, lengths, c, h, d, bs, sel, scale in (
        ("prefill-8x1k", [1024]*8, 256, 32, 128, 32, 16, 1.0),
        ("prefill-4x1k", [1024]*4, 128, 32, 128, 32, 16, 1.0),
        ("prefill-ragged", [31, 1025, 4097], 163, 32, 128, 32, 16, .08838834764831845),
        ("prefill-long-context", [16384], 256, 32, 128, 64, 32, .08838834764831845),
        ("prefill-wide-gqa", [2048]*4, 256, 64, 64, 32, 8, .125),
    )
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    lengths, bs, sel = cfg["lengths"], cfg["block"], cfg["selected"]
    t, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k = (torch.randn(shape, generator=gen, device="cpu").to(getattr(torch, cfg["dtype"]))
            for shape in (cfg["shape"], cfg["other_shape"]))
    offsets = list(accumulate(lengths, initial=0))
    chunks = list(accumulate(((n + bs - 1) // bs for n in lengths), initial=0))
    tokens = [[i, j] for i, n in enumerate(lengths) for j in range(n)]
    meta = tuple(torch.tensor(x, dtype=torch.int32) for x in (offsets, chunks, tokens))

    # 原 _nsa_topk_scores 按请求计算。只分查询行，保留每个头的完整归一化区间。
    out = torch.full((t, kv, sel), -1, dtype=torch.int32)
    out.current = meta[-1][:, 1, None, None] // bs
    out.scores = torch.full((t, kv, (max(lengths) + bs - 1) // bs), -torch.inf)
    for i, n in enumerate(lengths):
        key = k[chunks[i]:chunks[i+1]].float()
        block = torch.arange(len(key))
        for start in range(0, n, 512):
            end = min(start + 512, n)
            rows = slice(offsets[i] + start, offsets[i] + end)
            query = (q[rows] * cfg["scale"]).float().view(-1, kv, h // kv, d)
            logits = torch.einsum("thgd,nhd->thgn", query, key)
            pos = torch.arange(start, end)[:, None, None, None]
            closed, current = (pos + 1) // bs, pos // bs
            lse = logits.masked_fill(block >= closed, -torch.inf).logsumexp(-1, keepdim=True)
            p = (logits.masked_fill(block >= current, -torch.inf) - torch.where(closed > 0, lse, 0.)).exp()
            special = (block == 0) | (block == current - 1) | (block == current)
            scores = torch.where(special, 1., p).sum(2).masked_fill(block > current.squeeze(-1), -torch.inf)
            out.scores[rows, :, :len(key)] = scores
            values, ids = scores.topk(min(sel, len(key)))
            out[rows, :, :ids.size(-1)] = ids.int().masked_fill(values == -torch.inf, -1)
    return (q, k, *meta), out


def variants(case):
    return {
        "torch_nsa_lse": "按已结束块计算 logsumexp，再对各分组头的概率求和",
        "torch_nsa_softmax": "复用已结束块的 softmax，覆盖首块、前一块和当前块的优先分",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    bs, sel = cfg["block"], cfg["selected"]
    _, heads, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    groups = heads // kv
    length = max(cfg["lengths"])
    count = (length + bs - 1) // bs

    def run(q, k, offsets, chunks, tokens):
        slot = torch.arange(count, dtype=torch.int32, device=q.device)
        src = torch.minimum(chunks[:-1, None] + slot, chunks[1:, None] - 1)
        keys = k.index_select(0, src.flatten().long()).view(-1, count, kv, d)
        keys = keys.transpose(1, 2).reshape(-1, count, d).float().transpose(1, 2)
        parts = []
        # 限制最长请求的分数矩阵，短请求按批次一次计算。
        for start in range(0, length, 2048):
            pos = torch.arange(start, min(start + 2048, length), dtype=torch.int32, device=q.device)
            rows = torch.minimum(offsets[:-1, None] + pos, offsets[1:, None] - 1)
            x = q.index_select(0, rows.flatten().long()).view(-1, len(pos), kv, groups, d)
            # CPU 的 q * scale 先以 FP32 乘标量，再舍入到输入精度。避免预先将标量截为 FP16。
            scaled = (x.float() * cfg["scale"]).to(q.dtype).float()
            query = scaled.transpose(1, 2).reshape(-1, len(pos) * groups, d)
            logits = torch.bmm(query, keys).view(-1, len(pos), groups, count)
            closed = ((pos + 1) // bs).view(1, -1, 1, 1)
            current = (pos // bs).view(1, -1, 1)
            # 首块未结束时仅当前块有效，其优先分固定为 1，保留一列有限值避免空行 softmax。
            logits.masked_fill_(slot >= closed.clamp_min(1), -torch.inf)
            if variant == "torch_nsa_lse":
                p = (logits - logits.logsumexp(-1, keepdim=True)).exp()
            else:
                p = logits.softmax(-1)
            priority = (slot == 0) | (slot == current - 1) | (slot == current)
            scores = p.sum(2).masked_fill(priority, float(groups)).masked_fill(slot > current, -torch.inf)
            values, ids = scores.topk(sel)
            part = ids.int().masked_fill(values == -torch.inf, -1)
            parts.append(part.view(-1, kv, len(pos), sel))
        packed = torch.cat(parts, 2).transpose(1, 2).reshape(-1, kv, sel)
        return packed.index_select(0, (tokens[:, 0] * length + tokens[:, 1]).long())

    return run


def check(out, expected):
    import torch

    if not torch.equal(out == -1, expected == -1):
        raise AssertionError("unfilled top-k slots differ")
    if not ((out >= -1) & (out <= expected.current)).all():
        raise AssertionError("non-causal or invalid block id")
    ordered = out.sort(-1).values
    if ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any():
        raise AssertionError("duplicate selected block")
    actual, target = (expected.scores.gather(-1, x.clamp_min(0).long()).masked_fill(x < 0, -torch.inf)
                      for x in (out, expected))
    torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-6)

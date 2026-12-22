"""MLAPagedFwdOp. Exclude Kimi FP8 and the 2.25 GiB ds-v3-32k cache."""
import random
from zlib import crc32

OP = "MLAPagedFwdOp"
CASES = {
    f"{name}-{dtype}-{dtype}": dict(
        shape=[pages, 64, 576], other_shape=[len(lengths), queries, 128, 576],
        lengths=lengths, width=width, rank=512, dtype=dtype, backend="torch",
    )
    for name, pages, width, queries, lengths, types in (
        ("ds-v3-4k", 4096, 64, 1, [4096] * 64, ("bfloat16", "float16")),
        ("ds-v3-mtp", 4096, 128, 2, [8192] * 32, ("bfloat16",)),
        ("ds-v3-ragged", 1024, 40, 1, [2500, 1, 700, 1777, 2560, 300, 999, 2048], ("bfloat16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["other_shape"]
    pages, page, _ = cfg["shape"]
    width, rank = cfg["width"], cfg["rank"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    q = torch.randn(cfg["other_shape"], generator=gen, dtype=torch.float32).to(dtype)
    cache = torch.empty(cfg["shape"], dtype=dtype)
    for part in cache.flatten().split(1 << 24):
        part.copy_(torch.randn(part.shape, generator=gen, dtype=torch.float32))
    # These manifest rows all have enough pages for disjoint random assignments.
    rng = random.Random(1235 ^ crc32(f"{OP}:block_table".encode()))
    table = torch.tensor(rng.sample(range(pages), b * width), dtype=torch.int32).view(b, width)
    lengths = torch.tensor(cfg["lengths"], dtype=torch.int32)
    out = torch.empty(b, s, h, rank, dtype=dtype)
    lse = torch.empty(b, s, h, dtype=torch.float32)
    for i, length in enumerate(cfg["lengths"]):
        ids = table[i, :(length + page - 1) // page].long()
        keys = cache[ids].flatten(0, 1)[:length].float()
        scores = torch.einsum("shd,nd->shn", q[i].float(), keys) * d**-0.5
        hidden = torch.arange(length) > (torch.arange(s) + length - s)[:, None]
        scores.masked_fill_(hidden[:, None], -torch.inf)
        lse[i] = scores.logsumexp(-1)
        out[i] = torch.einsum("shn,nd->shd", scores.softmax(-1), keys[:, :rank])
    return (q, cache, table, lengths), (out, lse)


def variants(case):
    return {
        "torch_softmax": "按请求聚合有效缓存页，分别计算 softmax 和自然对数 LSE",
        "torch_reuse": "复用最大值和指数行和计算 LSE，先乘缓存前 512 列再归一化",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, d = cfg["other_shape"]
    page, rank = cfg["shape"][1], cfg["rank"]
    length = page * cfg["width"]
    step = max(1, (1 << 24) // (length * d))

    def run(q, cache, table, lengths):
        out = q.new_empty((b, s, h, rank))
        lse = q.new_empty((b, s, h), dtype=torch.float32)
        pos = lengths[:, None] + torch.arange(s, dtype=torch.int32, device=q.device) - s
        mask = torch.arange(length, dtype=torch.int32, device=q.device) > pos[..., None]
        for i in range(0, b, step):
            rows = slice(i, i + step)
            ids = table[rows].flatten()
            keys = cache.view(-1, page * d).index_select(0, ids).view(-1, length, d).float()
            scores = torch.bmm(q[rows].flatten(1, 2).float(), keys.transpose(1, 2)) * d**-0.5
            scores = scores.view(-1, s, h, length).masked_fill(mask[rows, :, None], -torch.inf)
            values = keys[:, :, :rank]
            if variant == "torch_softmax":
                stats = scores.logsumexp(-1)
                y = torch.bmm(scores.softmax(-1).flatten(1, 2), values)
            else:
                peak = scores.amax(-1, keepdim=True)
                weights = (scores - peak).exp()
                total = weights.sum(-1, keepdim=True)
                stats = (total.log() + peak).squeeze(-1)
                y = torch.bmm(weights.flatten(1, 2), values) / total.flatten(1, 2)
            out[rows] = y.view(-1, s, h, rank).to(q.dtype)
            lse[rows] = stats
        return out, lse

    return run


def check(out, expected):
    import torch

    actual, lse = out
    ref, ref_lse = expected
    eps = torch.finfo(ref.dtype).eps
    torch.testing.assert_close(actual, ref, atol=eps, rtol=eps, equal_nan=True)
    # MLAPagedWorkload applies one normalized error gate across the full output.
    error = energy = 0.
    for a, b in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
        finite = torch.isfinite(b)
        a, b = a.masked_fill(~finite, 0).double(), b.masked_fill(~finite, 0).double()
        error += float((a - b).square().sum())
        energy += float((a.square() + b.square()).sum())
    if error > eps * eps / 10 * energy:
        raise AssertionError("normalized squared error exceeds eps squared / 10")
    torch.testing.assert_close(lse, ref_lse, atol=2e-4, rtol=1e-6, equal_nan=True)

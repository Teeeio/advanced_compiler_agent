"""MLAPagedFwdOp 的 64 路 32K 解码，按请求分组，不切分 softmax 的键轴。"""
import random
from zlib import crc32

if __package__:
    from .mla_paged import OP, check, variants
else:
    from mla_paged import OP, check, variants

CASES = {
    "ds-v3-32k-bfloat16-bfloat16": dict(
        shape=[32768, 64, 576], other_shape=[64, 1, 128, 576], width=512, rank=512,
        dtype="bfloat16", backend="torch", large=True, chunks=16,
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    batch, queries, heads, dim = cfg["other_shape"]
    pages, page, _ = cfg["shape"]
    width, rank = cfg["width"], cfg["rank"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(cfg["other_shape"], generator=gen, device="cpu").to(dtype)
    cache = torch.empty(cfg["shape"], dtype=dtype, device="cpu")
    for part in cache.flatten().split(1 << 24):
        part.copy_(torch.randn(part.shape, generator=gen, device="cpu"))
    rng = random.Random(1235 ^ crc32(f"{OP}:block_table".encode()))
    table = torch.tensor(rng.sample(range(pages), batch * width), dtype=torch.int32).view(batch, width)
    lengths = torch.full((batch,), width * page, dtype=torch.int32)
    out = torch.empty(batch, queries, heads, rank, dtype=dtype)
    lse = torch.empty(batch, queries, heads, dtype=torch.float32)
    # 每个请求恰有一个查询，位于最后一个键。没有被因果掩码排除的有效键。
    for i in range(batch):
        keys = cache[table[i].long()].flatten(0, 1).float()
        scores = torch.einsum("shd,nd->shn", q[i].float(), keys) * dim**-0.5
        lse[i] = scores.logsumexp(-1)
        out[i] = torch.einsum("shn,nd->shd", scores.softmax(-1), keys[:, :rank]).to(dtype)
    return (q, cache, table, lengths), (out, lse)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    batch, queries, heads, dim = cfg["other_shape"]
    page, rank = cfg["shape"][1], cfg["rank"]
    length = page * cfg["width"]
    step = batch // cfg["chunks"]

    def run(q, cache, table, lengths):
        out = q.new_empty((batch, queries, heads, rank))
        lse = q.new_empty((batch, queries, heads), dtype=torch.float32)
        columns = torch.arange(length, device=q.device, dtype=torch.int32)
        for start in range(0, batch, step):
            rows = slice(start, start + step)
            keys = cache.index_select(0, table[rows].flatten()).view(-1, length, dim).float()
            score = torch.bmm(q[rows, 0].float(), keys.transpose(1, 2)) * dim**-0.5
            score = score.masked_fill(columns >= lengths[rows, None, None], -torch.inf)
            if variant == "torch_softmax":
                stats = score.logsumexp(-1)
                y = torch.bmm(score.softmax(-1), keys[:, :, :rank])
            else:
                peak = score.amax(-1, keepdim=True)
                weight = (score - peak).exp()
                mass = weight.sum(-1, keepdim=True)
                stats = (peak + mass.log()).squeeze(-1)
                y = torch.bmm(weight, keys[:, :, :rank]) / mass
            out[rows, 0] = y.to(q.dtype)
            lse[rows, 0] = stats
        return out, lse

    return run

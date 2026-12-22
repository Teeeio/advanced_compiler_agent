"""MLAPagedFwdOp 的 Kimi K2 E4M3FN 页池。每次按请求取页、解码、缩放。"""
import random
from zlib import crc32

if __package__:
    from .fp8_bytes import decode
    from .mla_paged import OP, variants, check
else:
    from fp8_bytes import decode
    from mla_paged import OP, variants, check


CASES = {
    "kimi-k2-fp8-bfloat16-float8_e4m3fn": dict(
        shape=[32768, 64, 576], other_shape=[128, 1, 64, 576], width=256,
        lengths=[16384]*128, rank=512, dtype="bfloat16", cache_dtype="float8_e4m3fn",
        backend="torch", large=True, chunks=128,
    ),
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, dim = cfg["other_shape"]
    pages, page, _ = cfg["shape"]
    rank = cfg["rank"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(cfg["other_shape"], generator=gen).bfloat16()
    cache = torch.empty(cfg["shape"], dtype=torch.float8_e4m3fn)
    for part in cache.flatten().split(1 << 24):
        part.copy_(torch.randn(part.shape, generator=gen))
    # 原 MLAPagedCall 的元数据固定。仅缓存按 0.5 反量化，值取反量化后前 512 列。
    rng = random.Random(1235 ^ crc32(f"{OP}:block_table".encode()))
    table = torch.tensor(rng.sample(range(pages), b * cfg["width"]), dtype=torch.int32).view(b, -1)
    lengths = torch.tensor(cfg["lengths"], dtype=torch.int32)
    scale = torch.tensor([.5], dtype=torch.float32)
    out = torch.empty(b, s, h, rank, dtype=q.dtype)
    lse = torch.empty(b, s, h, dtype=torch.float32)
    for i, length in enumerate(cfg["lengths"]):
        ids = table[i, :(length + page - 1) // page].long()
        rows = cache.view(torch.uint8)[ids].view(-1, dim)[:length]
        keys = rows.view(torch.float8_e4m3fn).float() * scale[0]
        scores = torch.einsum("shd,nd->shn", q[i].float(), keys) * dim**-0.5
        # 清单每个请求仅一个查询，位置是最后一个键，全部有效键可见。
        lse[i] = scores.logsumexp(-1)
        out[i] = torch.einsum("shn,nd->shd", scores.softmax(-1), keys[:, :rank])
    return (q, cache, table, lengths, scale), (out, lse)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, dim = cfg["other_shape"]
    rank = cfg["rank"]
    width = cfg["shape"][1] * cfg["width"]

    def run(q, cache, table, lengths, scale):
        out = q.new_empty((b, s, h, rank))
        lse = q.new_empty((b, s, h), dtype=torch.float32)
        pos = torch.arange(width, dtype=torch.int32, device=q.device)
        for i in range(b):
            raw = cache.view(torch.uint8).index_select(0, table[i]).view(-1, dim)
            keys = decode(raw.view(torch.float8_e4m3fn)) * scale
            scores = (q[i].float() @ keys.T) * dim**-0.5
            scores.masked_fill_(pos >= lengths[i:i + 1], -torch.inf)
            values = keys[:, :rank]
            if variant == "torch_softmax":
                stats = scores.logsumexp(-1)
                y = scores.softmax(-1) @ values
            else:
                peak = scores.amax(-1, keepdim=True)
                weights = (scores - peak).exp()
                total = weights.sum(-1, keepdim=True)
                stats = (total.log() + peak).squeeze(-1)
                y = (weights @ values) / total
            out[i] = y.to(q.dtype)
            lse[i] = stats
        return out, lse

    return run

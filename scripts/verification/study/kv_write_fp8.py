"""Saturating K/V writes. Both device variants clone both complete FP8 page pools."""
import random
from zlib import crc32

if __package__:
    from .fp8_bytes import encode
    from .kv_write import OP, check
else:
    from fp8_bytes import encode
    from kv_write import OP, check

CASES = {
    f"{label}-{kind}-float8_e4m3fn": dict(
        shape=[tokens, 4, 128], other_shape=[pages, size, 4, 128],
        dtype=kind, cache_dtype="float8_e4m3fn", backend="torch",
    )
    for label, kind, tokens, pages, size in (
        ("qwen3-235b-fp8", "bfloat16", 4096, 4096, 16),
        ("qwen3-235b-fp8-fp16", "float16", 1024, 512, 32),
    )
}


def sample(seed, name, shape):
    import torch

    gen = torch.Generator().manual_seed(seed ^ crc32(name.encode()))
    return torch.randn(shape, generator=gen, dtype=torch.float32)


def slot_mapping(op, pages, size, tokens):
    import torch

    rng = random.Random(1235 ^ crc32(f"{op}:slot_mapping".encode()))
    return torch.tensor(rng.sample(range(pages * size), tokens), dtype=torch.int64)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])
    k, v = (sample(seed, "PagedKVCacheWriteCall:" + tag, cfg["shape"]).to(dtype) for tag in ("k", "v"))
    pool = sample(seed, "PagedKVCacheWriteCall:pages", cfg["other_shape"])
    keys, values = pool.to(torch.float8_e4m3fn), (-pool).to(torch.float8_e4m3fn)
    slots = slot_mapping(OP, *keys.shape[:2], len(k))
    ks, vs = torch.tensor([1.25], dtype=torch.float32), torch.tensor([0.75], dtype=torch.float32)
    expected = keys.clone(), values.clone()
    for dst, src, scale in zip(expected, (k, v), (ks, vs)):
        stored = (src.float() / scale[0]).clamp(-448., 448.).to(dst.dtype)
        dst.view(torch.uint8).flatten(0, 1)[slots] = stored.view(torch.uint8)
    return (k, v, keys, values, slots, ks, vs), expected


def variants(case):
    return {
        "torch_indexed": "克隆完整缓存，按有效槽位以高级索引写入饱和量化后的 E4M3FN 字节",
        "torch_index_copy": "克隆完整缓存，按有效槽位以 index_copy_ 写入饱和量化后的 E4M3FN 字节",
    }


def scatter(variant, cache, rows, selected, scale):
    import torch

    out = cache.view(torch.uint8).clone()
    flat = out.flatten(0, 1)
    raw = encode((selected.float() / scale).clamp(-448., 448.)).view(torch.uint8)
    if variant == "torch_indexed":
        flat[rows] = raw
    else:
        flat.index_copy_(0, rows, raw)
    return out.view(cache.dtype)


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)

    def run(k, v, keys, values, slots, k_scale, v_scale):
        valid = (slots >= 0).nonzero().flatten()
        rows = slots.index_select(0, valid)
        return (scatter(variant, keys, rows, k.index_select(0, valid), k_scale),
                scatter(variant, values, rows, v.index_select(0, valid), v_scale))

    return run

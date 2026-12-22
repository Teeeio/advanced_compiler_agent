"""Non-quantized paged KV writes. Both timed functions clone both pools."""
import random
from zlib import crc32

OP = "PagedKVCacheWriteFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[tokens, heads, dim], other_shape=[pages, size, heads, dim],
                            dtype=dtype, backend="torch")
    for label, tokens, heads, dim, pages, size, types in (
        ("llama-8b-decode", 64, 8, 128, 4096, 16, ("bfloat16", "float16")),
        ("llama-8b-prefill", 8192, 8, 128, 4096, 16, ("bfloat16",)),
        ("gpt-oss-120b", 256, 8, 64, 4096, 16, ("bfloat16",)),
        ("odd-tokens-and-page", 7, 2, 64, 5, 7, ("float16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])

    def sample(shape, tag):
        gen = torch.Generator().manual_seed(seed ^ crc32(f"PagedKVCacheWriteCall:{tag}".encode()))
        return torch.randn(shape, dtype=torch.float32, generator=gen).to(dtype)

    k, v = (sample(cfg["shape"], tag) for tag in ("k", "v"))
    keys = sample(cfg["other_shape"], "pages")
    values = -keys
    pages, size = cfg["other_shape"][:2]
    rng = random.Random(1235 ^ crc32(f"{OP}:slot_mapping".encode()))
    slots = torch.tensor(rng.sample(range(pages * size), len(k)), dtype=torch.int64)
    expected = keys.clone(), values.clone()
    for dst, src in zip(expected, (k, v)):
        dst.flatten(0, 1)[slots] = src
    return (k, v, keys, values, slots), expected


def variants(case):
    return {
        "torch_indexed": "克隆两整个页池，按有效槽位执行高级索引写入",
        "torch_index_copy": "克隆两整个页池，按有效槽位以 index_copy_ 逐行写入",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)

    def run(k, v, keys, values, slots):
        out = keys.clone(), values.clone()
        valid = (slots >= 0).nonzero().flatten()
        rows = slots.index_select(0, valid)
        for dst, src in zip(out, (k, v)):
            flat = dst.flatten(0, 1)
            selected = src.index_select(0, valid)
            if variant == "torch_indexed":
                flat[rows] = selected
            else:
                flat.index_copy_(0, rows, selected)
        return out

    return run


def check(out, expected):
    import torch

    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape or actual.dtype != ref.dtype or not torch.equal(
                actual.view(torch.uint8), ref.view(torch.uint8)):
            raise AssertionError("K/V cache mismatch, including untouched slots")

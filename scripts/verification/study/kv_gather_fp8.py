"""Original fragmented FP8 pages and write-only destination, software E4M3FN decode."""
from itertools import accumulate
from zlib import crc32

if __package__:
    from .fp8_bytes import decode
    from .kv_gather import OP, check
else:
    from fp8_bytes import decode
    from kv_gather import OP, check

OUT_INDEX = 0
CASES = {
    label: dict(shape=[pages, 64, 576], other_shape=[sum(lengths), 576], width=width,
                dtype="float8_e4m3fn", out_dtype=kind, lengths=lengths, starts=starts, backend="torch")
    for label, pages, width, kind, lengths, starts in (
        ("ds-v3-chunk-fp8", 2048, 256, "bfloat16", [16384] * 8, None),
        ("mla-chunk-fp8-fp16", 256, 128, "float16", [2048, 6144], [3, 127]),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    pages, size, _ = cfg["shape"]
    lengths, starts = cfg["lengths"], cfg["starts"]
    gen = torch.Generator().manual_seed(seed ^ crc32(b"PagedKVCacheGatherCall:cache"))
    cache = torch.randn(cfg["shape"], generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn)
    dst = torch.full(cfg["other_shape"], torch.nan, dtype=getattr(torch, cfg["out_dtype"]))
    table = torch.randperm(pages, generator=torch.Generator().manual_seed(1235))
    table = table.view(len(lengths), cfg["width"]).int()
    cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    scale = torch.tensor([1.25], dtype=torch.float32)
    args = dst, cache, table, cu
    if starts is not None:
        args += (torch.tensor(starts, dtype=torch.int32),)
    slots = []
    for i, count in enumerate(lengths):
        pos = torch.arange(count) + (starts[i] if starts else 0)
        slots.append(table[i, pos // size].long() * size + pos % size)
    # CPU index_cpu may lack E4M3FN support. The byte view changes no selected bits.
    raw = cache.view(torch.uint8).flatten(0, 1)[torch.cat(slots)]
    return (*args, scale), (raw.view(cache.dtype).float() * scale).to(dst.dtype)


def variants(case):
    return {
        "torch_indices": "高级索引提取分页字节，按 E4M3FN 解码后乘 scale 写回 dst",
        "torch_index_select": "用 index_select 读取分页字节，再解码、缩放并写回 dst",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(dst, cache, table, cu, *metadata):
        # The manifest omits the optional seq_starts slot on the DS-v3 case.
        scale = metadata[-1]
        rows = torch.arange(len(dst), dtype=torch.int32, device=cache.device)
        request = (rows[:, None] >= cu[1:]).sum(1, dtype=torch.int32)
        pos = rows - cu.index_select(0, request)
        if len(metadata) == 2:
            pos = pos + metadata[0].index_select(0, request)
        size = cache.size(1)
        index = request * table.size(1) + pos // size
        slots = table.flatten().index_select(0, index) * size + pos % size
        raw = cache.view(torch.uint8).flatten(0, 1)
        selected = raw[slots.long()] if variant == "torch_indices" else raw.index_select(0, slots)
        return dst.copy_(decode(selected.view(cache.dtype)) * scale)

    return run

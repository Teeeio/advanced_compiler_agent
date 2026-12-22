"""Gather full non-FP8 cache workloads into a fresh write-only destination."""
from itertools import accumulate
from zlib import crc32

OP = "PagedKVCacheGatherFwdOp"
CASES = {
    name: dict(shape=[pages, size, *row], other_shape=[sum(lengths), *row], width=width,
               dtype=dtype, lengths=lengths, starts=starts, backend="torch")
    for name, pages, size, width, row, dtype, lengths, starts in (
        ("ds-v3-mixed-bf16", 6144, 64, 1024, [576], "bfloat16", [2048, 4096, 8192, 16384, 32768, 65536], None),
        ("llama-70b-cp-bf16", 4096, 16, 512, [8, 128], "bfloat16", [4096]*8, [2048]*8),
        ("mla-small-fp16", 8, 64, 4, [576], "float16", [17, 14], None),
        ("llama-cp-unaligned-bf16", 128, 16, 64, [8, 128], "bfloat16", [17, 1007], [15, 1]),
        ("mla-b256-bf16", 2048, 64, 8, [576], "bfloat16", [512]*256, None),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    pages, size = cfg["shape"][:2]
    lengths, starts = cfg["lengths"], cfg["starts"]
    gen = torch.Generator().manual_seed(seed ^ crc32(b"PagedKVCacheGatherCall:cache"))
    cache = torch.randn(cfg["shape"], dtype=torch.float32, generator=gen).to(getattr(torch, cfg["dtype"]))
    # Every non-FP8 manifest pool holds the full fragmented table.
    table = torch.randperm(pages, generator=torch.Generator().manual_seed(1235))
    table = table[:len(lengths)*cfg["width"]].view(len(lengths), -1).int()
    cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    args = cache, table, cu
    if starts is not None:
        args += (torch.tensor(starts, dtype=torch.int32),)
    slots = []
    for i, count in enumerate(lengths):
        pos = torch.arange(count) + (starts[i] if starts else 0)
        slots.append(table[i, pos // size].long() * size + pos % size)
    return args, cache.flatten(0, 1)[torch.cat(slots)]


def variants(case):
    return {
        "torch_indices": "按逻辑行求物理槽位，以高级索引读取，再写到新目标",
        "torch_index_select": "按相同规则求物理槽位，以 index_select 直接写到新目标",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    shape = CASES[case]["other_shape"]

    def run(cache, table, cu, starts=None):
        # No input is writeable under the study protocol. Both arms include
        # destination initialization so a partially unwritten result fails.
        dst = cache.new_full(shape, torch.nan)
        rows = torch.arange(shape[0], dtype=torch.int32, device=cache.device)
        request = (rows[:, None] >= cu[1:]).sum(1, dtype=torch.int32)
        pos = rows - cu.index_select(0, request)
        if starts is not None:
            pos = pos + starts.index_select(0, request)
        size = cache.size(1)
        index = request * table.size(1) + pos // size
        slots = table.flatten().index_select(0, index) * size + pos % size
        flat = cache.flatten(0, 1)
        if variant == "torch_indices":
            dst.copy_(flat[slots.long()])
        else:
            torch.index_select(flat, 0, slots, out=dst)
        return dst

    return run


def check(out, expected):
    import torch

    if out.shape != expected.shape or out.dtype != expected.dtype or not torch.equal(
            out.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError("Gathered cache differs from CPU rows")

"""MLA cache write on an isolated clone. Timing includes cloning the full pool.

Non-FP8 workloads only. Use study seeds for tagged tensors and the fixed
manifest seed for sample_indices. The only fused case is interleaved RoPE.
"""
import random
from zlib import crc32

OP = "MLAKVCacheWriteFwdOp"
CASES = {
    name: dict(shape=[n, 512], other_shape=[n, 64], dtype=kind, backend="hybrid", rope=rope)
    for name, n, kind, rope in (
        ("ds-v3-decode-bfloat16-bfloat16", 64, "bfloat16", False),
        ("ds-v3-prefill-bfloat16-bfloat16", 16384, "bfloat16", False),
        ("ds-v3-prefill-float16-float16", 16384, "float16", False),
        ("kimi-k2-rope-bfloat16-bfloat16-bfloat16", 128, "bfloat16", True),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])

    def sample(shape, tag):
        gen = torch.Generator().manual_seed(seed ^ crc32(f"MLAKVCacheWriteCall:{tag}".encode()))
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)

    kv, pe = sample(cfg["shape"], "kv_c"), sample(cfg["other_shape"], "k_pe")
    cache = sample((2048, 64, 576), "kv_cache")
    rng = random.Random(1235 ^ crc32(f"{OP}:slot_mapping".encode()))
    slots = torch.tensor(rng.sample(range(2048 * 64), len(kv)), dtype=torch.int64)
    args = kv, pe, cache, slots
    if cfg["rope"]:
        positions = torch.arange(len(kv), dtype=torch.int64)
        steps = torch.arange(0, 64, 2, dtype=torch.float64) / 64
        angles = torch.arange(131072, dtype=torch.float64)[:, None] / (10000. ** steps)
        table = torch.cat([angles.cos(), angles.sin()], -1).to(dtype)
        args += positions, table
        c, s = table[positions].float().chunk(2, -1)
        a, b = pe[:, 0::2].float(), pe[:, 1::2].float()
        pe = torch.stack((a*c - b*s, b*c + a*s), -1).flatten(1).to(dtype)
    expected = cache.clone()
    expected.view(-1, 576)[slots] = torch.cat((kv, pe), -1)
    return args, expected


def variants(case):
    return {
        "torch_concat": "克隆整池，torch.cat 拼接后按槽位原地写入",
        "tl_concat": "克隆整池，TileLang 拼接后按相同槽位原地写入",
    }


def _compile(rows, dtype):
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def concat(m, kind):
        @T.prim_func
        def main(A: T.Tensor((m, 512), kind), B: T.Tensor((m, 64), kind),
                 C: T.Tensor((m, 576), kind)):
            with T.Kernel(m // 2, is_npu=True) as (pid, vid):
                r = pid * 2 + vid
                latent = T.alloc_ub((1, 512), kind)
                pos = T.alloc_ub((1, 64), kind)
                with T.Scope("V"):
                    T.copy(A[r, 0], latent)
                    T.copy(B[r, 0], pos)
                    T.barrier_all()
                    T.copy(latent, C[r, 0])
                    T.copy(pos, C[r, 512])
        return main

    return concat(rows, dtype)


def build(case, variant):
    import torch

    cfg = CASES[case]
    if variant not in variants(case):
        raise ValueError(variant)
    kernel = _compile(cfg["shape"][0], cfg["dtype"]) if variant == "tl_concat" else None

    def run(kv, pe, cache, slots, positions=None, table=None):
        out = cache.clone()
        if positions is not None:
            c, s = table.index_select(0, positions).float().chunk(2, -1)
            a, b = pe.float().view(len(pe), 32, 2).unbind(-1)
            pe = torch.stack((a*c - b*s, b*c + a*s), -1).flatten(1).to(pe.dtype)
        values = kernel(kv, pe) if kernel is not None else torch.cat((kv, pe), -1)
        valid = (slots >= 0).nonzero().flatten()
        out.view(-1, 576).index_copy_(0, slots.index_select(0, valid), values.index_select(0, valid))
        return out

    return run


def check(out, expected):
    import torch

    # Stricter than the rotated-column rounding interval: require the FP32 path.
    if out.shape != expected.shape or out.dtype != expected.dtype or not torch.equal(
            out.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError("MLA cache mismatch, including untouched slots")

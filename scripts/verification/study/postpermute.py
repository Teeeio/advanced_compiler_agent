"""MoEPostPermute: seven unique contiguous workloads with no routing epilogue."""
import random
from zlib import crc32

OP = "MoEPostPermuteFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[tokens * k, hidden], other_shape=[tokens, k],
                            dtype=dtype, backend="torch")
    for label, tokens, k, hidden, types in (
        ("decode-t32", 32, 2, 128, ("float16", "bfloat16")),
        ("prefill-t512", 512, 2, 128, ("float16", "bfloat16")),
        ("ds-v3-ep8-t100", 100, 8, 7168, ("float16", "bfloat16")),
        ("qwen3-30b-ep8-b1", 1, 8, 2048, ("bfloat16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows = torch.randn(cfg["shape"], generator=gen, device="cpu", dtype=torch.float32).to(getattr(torch, cfg["dtype"]))
    weights = torch.randn(cfg["other_shape"], generator=gen, device="cpu", dtype=torch.float32)
    # Manifest sample_indices uses a private stream, independent of the input seed.
    ids = random.Random(1235 ^ crc32(f"{OP}:inverse_indices".encode())).sample(range(len(rows)), weights.numel())
    inverse = torch.tensor(ids, dtype=torch.int32, device="cpu")
    gathered = rows[inverse.long()].float().view(*weights.shape, -1)
    ref = (gathered * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
    return (rows, weights, inverse), ref


def variants(case):
    return {
        "torch_advanced": "逆索引升至 int64，经高级索引重排专家输出",
        "torch_index_select": "直接用 int32 逆索引按行 index_select，保持 FP32 路由权重和累加",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(rows, weights, inverse):
        if variant == "torch_advanced":
            selected = rows[inverse.long()]
        else:
            selected = torch.index_select(rows, 0, inverse)
        routes = selected.float().view(*weights.shape, -1)
        return (routes * weights[:, :, None]).sum(dim=1).to(rows.dtype)

    return run


def check(out, expected):
    import torch

    # workloads/moe.py post_permute_verification, routed_scaling_factor = 1.
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

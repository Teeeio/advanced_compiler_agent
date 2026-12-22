"""FusedMoESharedExpertFwdOp 中没有共享权重的 Qwen3-235B。

原接口返回 (None, routed)。先检查缺省位，再把唯一实张量交给计时层。
该例不能证明带共享权重的路径。
"""
from zlib import crc32

if __package__:
    from . import moe_fused_more as fused
    from .moe_grouped_up import sample
else:
    import moe_fused_more as fused
    from moe_grouped_up import sample

OP = "FusedMoESharedExpertFwdOp"
variants, check = fused.variants, fused.routed.check
CASES = {
    "qwen3-235b-t512-bfloat16": dict(shape=[128, 3072, 4096], other_shape=[512, 4096], k=8,
                                      dtype="bfloat16", backend="torch", large=True, chunks=8)
}


def tensor_output(pair):
    shared, routed = pair
    if shared is not None:
        raise AssertionError("Qwen3-235B has no shared weights")
    return routed


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, h = cfg["other_shape"]
    e, n, _ = cfg["shape"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = sample((t, h), torch.bfloat16, gen, .1)
    torch.randn(t, e, generator=gen, device="cpu")  # 清单原始 gating 的随机数消耗
    gu = sample(cfg["shape"], torch.bfloat16, gen, .02)
    down = sample((e, h, n // 2), torch.bfloat16, gen, .02)
    # 与普通 FusedMoE 的形状相同，但随机流由实际 workload 类名决定。
    router = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(b"FusedMoESharedExpertWorkload:"))
    logits = torch.randn(t, e, generator=router, device="cpu")
    scores = logits.softmax(-1)
    ids = scores.topk(cfg["k"], sorted=False).indices
    if next(fused.admissible(scores, ids), None) is not None:
        raise ValueError("unexpected near-tied routing in the fixed Qwen workload")
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True)
    routed = fused.routed.reference(x, gu, down, weights, ids, ())
    return (x, logits, gu, down), tensor_output((None, routed))


def forward(x, logits, gu, down, cfg, variant):
    values, ids = logits.softmax(-1).topk(cfg["k"], sorted=False)
    weights = values / values.sum(1, keepdim=True)
    # 每批 32 个路由块，所选门控和上投影权重转 FP32 后为 1.5 GiB。
    return None, fused.routed.route(x, gu, down, weights, ids.int(), (), variant, cfg["chunks"])


def build(case, variant):
    def run(x, logits, gu, down):
        return tensor_output(forward(x, logits, gu, down, CASES[case], variant))

    return run

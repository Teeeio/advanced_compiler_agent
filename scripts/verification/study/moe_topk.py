"""FusedTopKFwdOp 的框架对照。按 CPU 路由分数校验专家集合，允许同分专家互换。"""

OP = "FusedTopKFwdOp"
BF = ("bfloat16",)
ALL_TYPES = ("bfloat16", "float16", "float32")
CASES = {
    f"{label}-{dtype}": dict(shape=[tokens, experts], dtype=dtype, k=8, scoring=scoring, bias=bias,
                             groups=groups, keep=keep, scale=scale, backend="torch")
    for label, tokens, experts, scoring, bias, groups, keep, scale, types in (
        ("kimi-k2-t32", 32, 384, "sigmoid", False, 1, 1, 1., BF),
        ("kimi-k2-t512", 512, 384, "sigmoid", False, 1, 1, 1., BF),
        ("kimi-k2-t4096", 4096, 384, "sigmoid", False, 1, 1, 1., BF),
        ("kimi-k2-t512-bias", 512, 384, "sigmoid", True, 1, 1, 1., ALL_TYPES),
        ("qwen3-235b-t32", 32, 128, "softmax", False, 1, 1, 1., BF),
        ("qwen3-235b-t512", 512, 128, "softmax", False, 1, 1, 1., ALL_TYPES),
        ("qwen3-235b-t4096", 4096, 128, "softmax", False, 1, 1, 1., BF),
        ("ds-v3-grouped-t1", 1, 256, "sigmoid", True, 8, 4, 2.5, BF),
        ("ds-v3-grouped-t32", 32, 256, "sigmoid", True, 8, 4, 2.5, BF),
        ("ds-v3-grouped-t64", 64, 256, "sigmoid", True, 8, 4, 2.5, ALL_TYPES),
        ("ds-v3-grouped-t4096", 4096, 256, "sigmoid", True, 8, 4, 2.5, BF),
    )
    for dtype in types
}


class RouterReference(tuple):
    """保留两个输出的协议，另存 CPU 选择分数以复核同分路由的未加偏置权重。"""


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, e = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(t, e, device="cpu", generator=rng).to(getattr(torch, cfg["dtype"]))
    args = (x,)
    scores = x.float().sigmoid() if cfg["scoring"] == "sigmoid" else x.float().softmax(-1)
    selection = scores
    if cfg["bias"]:
        bias = torch.randn(e, device="cpu", generator=rng)
        args += (bias,)
        selection = scores + bias
    if cfg["groups"] > 1:
        grouped = selection.reshape(t, cfg["groups"], -1)
        group_scores = grouped.topk(2).values.sum(-1)
        kept = group_scores.sort(dim=-1, descending=True, stable=True).indices[:, :cfg["keep"]]
        allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, kept, True)
        selection = grouped.masked_fill(~allowed.unsqueeze(-1), -torch.inf).flatten(1)
    ids = selection.topk(cfg["k"], sorted=False).indices
    values = scores.gather(1, ids)
    ref = RouterReference((values / values.sum(-1, keepdim=True) * cfg["scale"], ids.int()))
    ref.selection, ref.scores, ref.scale = selection, scores, cfg["scale"]
    return args, ref


def variants(case):
    return {
        "torch_topk": "按 FP32 选择分数直接 topk，再对无偏分数归一化",
        "torch_sort": "降序排序后取前八个专家，再对无偏分数归一化",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]

    def run(x, bias=None):
        scores = x.float().softmax(-1) if cfg["scoring"] == "softmax" else x.float().sigmoid()
        select = scores if bias is None else scores + bias
        if cfg["groups"] > 1:
            group = select.reshape(len(x), cfg["groups"], -1)
            totals = torch.topk(group, 2, dim=2).values.sum(2)
            kept = totals.topk(cfg["keep"]).indices
            allowed = torch.zeros_like(totals, dtype=torch.bool).scatter_(1, kept, True)
            select = group.masked_fill(~allowed[:, :, None], -torch.inf).flatten(1)
        if variant == "torch_topk":
            ids = select.topk(cfg["k"], sorted=False).indices
        else:
            ids = select.sort(descending=True).indices[:, :cfg["k"]]
        values = scores.gather(1, ids)
        return values / values.sum(1, keepdim=True) * cfg["scale"], ids.int().contiguous()

    return run


def check(out, expected):
    import torch

    weights, ids = out
    if ids.shape != expected[1].shape or ids.dtype != torch.int32:
        raise AssertionError("expert id shape or dtype")
    if not ((ids >= 0) & (ids < expected.scores.shape[1])).all() or not (ids.sort().values.diff() > 0).all():
        raise AssertionError("invalid or repeated expert")
    # 固定 CPU 参考选择的专家组，组内沿用 _Router 的分数容差，权重仍按返回顺序复核。
    chosen = expected.selection.gather(1, ids.long()).sort().values
    target = expected.selection.gather(1, expected[1].long()).sort().values
    kth = target[:, :1]
    reach = 2 * (1e-5 * kth.abs() + 1e-6)
    outside = expected.selection.scatter(1, ids.long(), -torch.inf).amax(1, keepdim=True)
    if (outside > kth + reach).any() or (chosen[:, :1] < kth - reach).any():
        raise AssertionError("expert outside admissible routing boundary")
    torch.testing.assert_close(chosen, target, rtol=1e-5, atol=1e-6)
    values = expected.scores.gather(1, ids.long())
    torch.testing.assert_close(weights, values / values.sum(1, keepdim=True) * expected.scale,
                               rtol=1e-4, atol=0)

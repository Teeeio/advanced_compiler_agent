"""MinP 框架对照。名称来自 perf/summary.csv，分布遵循 workloads/sampling.py。"""

OP = "MinPMaskFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[batch, vocab], dtype=dtype, backend="torch")
    for label, batch, vocab, types in (
        ("llama-8b-b1", 1, 128256, ("bfloat16", "float32")),
        ("llama-8b-b64", 64, 128256, ("bfloat16",)),
        ("llama-8b-b256", 256, 128256, ("float16", "bfloat16")),
        ("qwen3-235b-b128", 128, 151936, ("bfloat16",)),
        ("deepseek-v3-b17", 17, 129280, ("bfloat16",)),
        ("llama2-7b-b100", 100, 32000, ("float16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    batch, vocab = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device="cpu", generator=rng).to(
        getattr(torch, cfg["dtype"])
    )
    # CallWorkload 先物化概率参数，MinPMaskWorkload 再重新采样。
    torch.randn(batch, dtype=torch.float32, device="cpu", generator=rng)
    p = torch.rand(batch, dtype=torch.float32, device="cpu", generator=rng) * 0.2 + 0.05
    p[0] = 1.0
    if batch > 1:
        p[1] = 0.0

    values = logits.float()
    threshold = values.max(dim=1).values + torch.log(p)
    expected = logits.clone()
    expected[values < threshold[:, None]] = -torch.inf
    return (logits, p), expected


def variants(case):
    return {
        "torch_masked_fill": "FP32 行最大值加 log(min_p)，masked_fill 屏蔽低于阈值的项",
        "torch_where": "同一 FP32 阈值，用 where 在负无穷和原始 logits 之间选择",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(f"{case}: unknown MinP variant {variant}")

    def run(logits, p):
        values = logits.float()
        remove = values < (values.amax(-1) + p.log())[:, None]
        if variant == "torch_masked_fill":
            return logits.masked_fill(remove, -torch.inf)
        return torch.where(remove, -torch.inf, logits)

    return run


def check(out, expected):
    import torch

    if out.shape != expected.shape or out.dtype != expected.dtype:
        raise AssertionError("MinP output shape or dtype differs")
    if not torch.equal(out.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise AssertionError("MinP mask or retained logit bits differ from the CPU reference")

"""TopP 的全词表排序诊断。名称来自 perf/per_case.json，未使用 950PR 内核。"""

OP = "TopPMaskFwdOp"
_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
CASES = {
    f"{label}-{suffix}": dict(shape=[batch, vocab], dtype=_DTYPES[suffix], backend="torch")
    for label, batch, vocab, types in (
        ("llama-8b-b1", 1, 128256, ("bf16", "fp32")),
        ("llama-8b-b64", 64, 128256, ("bf16",)),
        ("llama-8b-b256", 256, 128256, ("fp16", "bf16")),
        ("qwen3-235b-b128", 128, 151936, ("bf16",)),
        ("gpt-oss-120b-b64", 64, 201088, ("bf16",)),
        ("deepseek-v3-b17", 17, 129280, ("bf16",)),
        ("llama2-7b-b100", 100, 32000, ("fp16",)),
    )
    for suffix in types
}


def reference(logits, p):
    """按相等概率组的首个位置计算严格大于该概率的总质量，分批限制 CPU 临时内存。"""
    import torch

    expected = logits.clone()
    for start in range(0, len(p), 8):
        rows = slice(start, start + 8)
        probs = logits[rows].float().softmax(-1)
        ordered, order = probs.sort(-1, descending=True)
        prefix = ordered.cumsum(-1) - ordered
        neg = -ordered
        first = torch.searchsorted(neg, neg).clamp_max_(ordered.size(1) - 1)
        remove = prefix.gather(1, first) >= p[rows, None]
        expected[rows].masked_fill_(torch.empty_like(remove).scatter_(1, order, remove), -torch.inf)
    return expected


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    batch, vocab = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device="cpu", generator=rng).to(
        getattr(torch, cfg["dtype"])
    )
    # 先推进 CallWorkload 物化 p 时所用的随机序列。
    torch.randn(batch, dtype=torch.float32, device="cpu", generator=rng)
    p = torch.rand(batch, dtype=torch.float32, device="cpu", generator=rng) * 0.45 + 0.5
    p[0] = 1.0
    return (logits, p), reference(logits, p)


def variants(case):
    return {
        "torch_sort_amin": "FP32 概率降序排序，归约保留项的最小概率作阈值",
        "torch_sort_gather": "同一概率排序，计数后 gather 边界概率，保留全部并列项",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(f"{case}: unknown TopP variant {variant}")

    def run(logits, p):
        probs = logits.float().softmax(-1)
        ordered = probs.sort(-1, descending=True).values
        remove = ordered.cumsum(-1) - ordered >= p[:, None]
        # 降序前缀只用于找阈值。在原概率上严格比较，避免切断同概率组。
        if variant == "torch_sort_amin":
            threshold = ordered.masked_fill(remove, torch.inf).amin(-1, keepdim=True)
        else:
            count = (~remove).sum(-1, keepdim=True, dtype=torch.int32)
            boundary = ordered.gather(1, (count - 1).clamp_min(0).long())
            threshold = boundary.masked_fill(count == 0, torch.inf)
        return logits.masked_fill(probs < threshold, -torch.inf)

    return run


def check(out, expected):
    import torch

    if out.shape != expected.shape or out.dtype != expected.dtype:
        raise AssertionError("TopP output shape or dtype differs")
    if not torch.equal(out.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise AssertionError("TopP mask or retained logit bits differ from the CPU reference")

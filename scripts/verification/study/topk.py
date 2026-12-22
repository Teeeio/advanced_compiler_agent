"""TopKMaskFwdOp 预验。按 sampling.yaml 的固定 k_list 取阈值，保留全部并列项。"""

OP = "TopKMaskFwdOp"
_MIXED = [1, 2, 5, 10, 20, 32, 50, 64, 100, 200, 500, 1000, 4000, 16000]
CASES = {
    f"{label}-{dtype}": dict(shape=[len(ks), vocab], dtype=dtype, ks=ks, backend="torch")
    for label, vocab, ks, dtypes in (
        ("llama-8b-b1", 128256, [50], ("bfloat16", "float32")),
        ("llama-8b-b64", 128256, [50] * 64, ("bfloat16",)),
        ("llama-8b-b256", 128256, [50] * 256, ("float16", "bfloat16")),
        ("qwen3-235b-b128", 151936, [20] * 128, ("bfloat16",)),
        ("gpt-oss-120b-b64", 201088, [50] * 64, ("bfloat16",)),
        ("gpt2-b17-mixed", 50257, _MIXED + [50257, 51257, 3], ("float16",)),
        ("deepseek-v3-b17-mixed", 129280, _MIXED + [129280, 130280, 3], ("bfloat16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["shape"], device="cpu", dtype=torch.float32, generator=rng)
    x = x.to(getattr(torch, cfg["dtype"]))
    k = torch.tensor(cfg["ks"], device="cpu", dtype=torch.int32)
    # workloads.sampling.top_k_mask
    values, vocab = x.float(), x.size(1)
    idx = k.long().clamp(max=vocab) - 1
    threshold = values.sort(-1, descending=True).values.gather(1, idx[:, None])
    keep = (values >= threshold) | (k >= vocab)[:, None]
    return (x, k), x.masked_fill(~keep, -torch.inf)


def variants(case):
    return {
        "torch_sort": "全词表排序后按行取第 k 大值",
        "torch_topk": "按清单中受限行的最大 k 做局部选择，所有并列项均保留",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    vocab = cfg["shape"][1]
    # 仅适用本批固定的 k_list。k >= V 的行直接保留，不参与选择宽度计算。
    width = max(k for k in cfg["ks"] if k < vocab) if variant == "torch_topk" else vocab

    def run(logits, k):
        values = logits.float()
        if variant == "torch_sort":
            ordered = values.sort(-1, descending=True).values
        else:
            ordered = values.topk(width, dim=-1, sorted=True).values
        idx = k.clamp_max(width).long() - 1
        threshold = ordered.gather(1, idx[:, None])
        return logits.masked_fill((values < threshold) & (k < vocab)[:, None], -torch.inf)

    return run


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape:
        raise AssertionError("TopK output shape or dtype differs")
    if not torch.equal(out.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise AssertionError("TopK mask or retained logit bits differ")

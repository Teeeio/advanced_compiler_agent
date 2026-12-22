"""TopKTopPMaskFwdOp: compare full sorts with bounded selection on fixed k lists."""

if __package__:
    from . import topk, topp
else:
    import topk
    import topp

OP = "TopKTopPMaskFwdOp"
CASES = {
    name: dict(topk.CASES[name]) for name in (
        "llama-8b-b1-bfloat16", "llama-8b-b1-float32", "llama-8b-b64-bfloat16",
        "llama-8b-b256-float16", "llama-8b-b256-bfloat16", "qwen3-235b-b128-bfloat16",
        "gpt2-b17-mixed-float16",
    )
}
CASES["deepseek-v3-b100-bfloat16"] = dict(
    shape=[100, 129280], dtype="bfloat16", ks=[40] * 100, backend="torch"
)
check = topp.check


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["shape"], dtype=torch.float32, device="cpu", generator=rng).to(getattr(torch, cfg["dtype"]))
    k = torch.tensor(cfg["ks"], dtype=torch.int32, device="cpu")
    # Call.materialize generates p before TopKTopPMaskWorkload replaces it.
    # Unlike TopPMaskWorkload this workload does not force p[0] to 1.
    torch.randn(len(x), dtype=torch.float32, device="cpu", generator=rng)
    p = torch.rand(len(x), dtype=torch.float32, device="cpu", generator=rng) * .45 + .5
    values = x.float()
    index = k.long().clamp_max(x.size(1)) - 1
    kth = values.sort(-1, descending=True).values.gather(1, index[:, None])
    keep = (values >= kth) | (k >= x.size(1))[:, None]
    return (x, k, p), topp.reference(x.masked_fill(~keep, -torch.inf), p)


def variants(case):
    return {
        "torch_sort_kp": "对原始 logits 和重新归一化的概率分别做全词表排序",
        "torch_topk_kp": "按清单的最大 k 局部选择，重新归一化时保留阈值处的全部并列项",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    vocab, ks = cfg["shape"][1], cfg["ks"]
    width = max(k for k in ks if k < vocab) if variant == "torch_topk_kp" else vocab
    # Rows with k >= vocab skip TopK, but still need the full TopP search.
    partial_p = width < vocab and max(ks) < vocab

    def run(logits, k, p):
        values = logits.float()
        ordered = (values.topk(width, dim=-1, sorted=True).values if width < vocab
                   else values.sort(-1, descending=True).values)
        index = k.clamp_max(width).long() - 1
        kth = ordered.gather(1, index[:, None])
        keep = (values >= kth) | (k >= vocab)[:, None]
        selected = logits.masked_fill(~keep, -torch.inf)
        probs = selected.float().softmax(-1)
        # Beyond width, every surviving token must tie with the kth logit.
        # Select the boundary from the prefix but compare against ALL tokens.
        ranked = (probs.topk(width, dim=-1, sorted=True).values if partial_p
                  else probs.sort(-1, descending=True).values)
        remove = ranked.cumsum(-1) - ranked >= p[:, None]
        boundary = ranked.masked_fill(remove, torch.inf).amin(-1, keepdim=True)
        return selected.masked_fill(probs < boundary, -torch.inf)

    return run

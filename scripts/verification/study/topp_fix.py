"""910B2C full TopP. The endpoint follows masks.py, the CPU oracle stays frozen."""

if __package__:
    from .topp import CASES, OP, inputs
else:
    from topp import CASES, OP, inputs


def variants(case):
    return {
        "torch_endpoint_amin": "单独处理概率端点，归约保留项的最小概率",
        "torch_endpoint_gather": "端点相同，计数后读取并列阈值",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(logits, p):
        probs = logits.float().softmax(-1)
        ordered = probs.sort(-1, descending=True).values
        cutoff = p[:, None]
        remove = ordered.cumsum(-1) - ordered >= cutoff
        if variant == "torch_endpoint_amin":
            boundary = ordered.masked_fill(remove, torch.inf).amin(-1, keepdim=True)
        else:
            count = (~remove).sum(-1, keepdim=True, dtype=torch.int32)
            boundary = ordered.gather(1, (count - 1).clamp_min(0).long())
        # At p=1 use the positive-weight endpoint from sampling/radix_reduce.py.
        # Tiny accumulated softmax errors can change the frozen CPU mask. A
        # disagreement still fails the bitwise check, including on the first row.
        mask = torch.where(cutoff == 1, probs == 0, probs < boundary)
        mask = (mask | (cutoff == 0)) & ~probs.isnan()
        return logits.masked_fill(mask, -torch.inf)

    return run


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape:
        raise AssertionError("TopP output shape or dtype differs")
    bits = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16}[out.dtype]
    diff = out.contiguous().view(bits) != expected.contiguous().view(bits)
    if diff.any():
        row, col = diff.nonzero()[0].tolist()
        extra = out.isneginf() & diff
        missed = expected.isneginf() & diff
        raise AssertionError(
            f"TopP diff row0={int(diff[0].sum())} rest={int(diff[1:].sum())} "
            f"extra_mask={int(extra.sum())} missed_mask={int(missed.sum())} "
            f"bits={int((diff & ~(extra | missed)).sum())} "
            f"first=({row},{col}) out={out[row,col].item()} cpu={expected[row,col].item()}"
        )

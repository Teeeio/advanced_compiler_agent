"""Threshold microbenchmark only. Excludes softmax, sorting and prefix construction."""

if __package__:
    from . import topp
else:
    import topp

OP = topp.OP
CASES = {name: dict(meta, backend="torch_threshold") for name, meta in topp.CASES.items()}
check = topp.check


def inputs(case, seed):
    (logits, p), expected = topp.inputs(case, seed)
    probs = logits.float().softmax(-1)
    ordered = probs.sort(-1, descending=True).values
    prefix = ordered.cumsum(-1) - ordered
    return (logits, p, probs, ordered, prefix), expected


def variants(case):
    return {
        "threshold_amin": "已知有序概率和前缀，归约最小保留概率并应用掩码",
        "threshold_gather": "已知有序概率和前缀，计数读取边界并应用掩码",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(logits, p, probs, ordered, prefix):
        remove = prefix >= p[:, None]
        if variant == "threshold_amin":
            boundary = ordered.masked_fill(remove, torch.inf).amin(-1, keepdim=True)
        else:
            count = (~remove).sum(-1, keepdim=True, dtype=torch.int32)
            boundary = ordered.gather(1, (count - 1).clamp_min(0).long())
            boundary = boundary.masked_fill(count == 0, torch.inf)
        return logits.masked_fill(probs < boundary, -torch.inf)

    return run

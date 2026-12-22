"""TopKSelectFwdOp. Original full windows; retain the sentinel for partially filled rows."""
OP = "TopKSelectFwdOp"
CASES = {
    name: dict(shape=[1, rows, size, 1], k=k, dtype="float32", backend="torch",
               large=rows > 1, chunks=4 if rows > 1 else 1)
    for name, rows, size, k in (
        ("ds-v32-topk-decode-b1", 1, 16384, 2048),
        ("prefill-k1024", 32768, 65536, 1024),
        ("prefill-k2048", 32768, 65536, 2048),
    )
}


def inputs(case, seed):
    import torch
    cfg = CASES[case]
    b, s, n, g = cfg["shape"]
    scores = torch.randn(cfg["shape"], generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    starts = torch.zeros((b, s), dtype=torch.int32)
    ends = torch.full_like(starts, n)
    # Full windows in attention_indexing.yaml. Keep CPU workspaces below one full score tensor.
    indices = torch.empty((b, s, g, cfg["k"]), dtype=torch.int32)
    for src, dst in zip(scores.split(512, 1), indices.split(512, 1)):
        dst.copy_(src.topk(cfg["k"], dim=2).indices.transpose(2, 3))
    indices.scores = scores
    return (scores, starts, ends), indices


def variants(case):
    return {"torch_sorted": "逐行取有序前 K 项", "torch_unordered": "只选前 K 项，不指定返回顺序"}


def build(case, variant):
    import torch
    cfg = CASES[case]
    if variant not in variants(case):
        raise ValueError(variant)

    def run(scores, starts, ends):
        n = scores.size(2)
        positions = torch.arange(n, dtype=torch.int32, device=scores.device)
        result = []
        for block, lo, hi in zip(*(x.chunk(cfg["chunks"], 1) for x in (scores, starts, ends))):
            valid = (positions >= lo[..., None]) & (positions < hi[..., None])
            masked = block.squeeze(-1).masked_fill(~valid, -torch.inf)
            values, indices = masked.topk(cfg["k"], dim=-1, sorted=variant == "torch_sorted")
            # All scores are finite standard-normal inputs. Only padding has a -inf value.
            result.append(indices.int().masked_fill(values == -torch.inf, n).unsqueeze(2))
        return torch.cat(result, 1) if len(result) > 1 else result[0]

    return run


def check(out, expected):
    import torch
    scores = expected.scores.squeeze(-1)
    n = scores.size(-1)
    # The manifest windows are full. Require exactly k distinct, in-bounds indices per row.
    # Equal scores are interchangeable, even at the cutoff. Compare selected values exactly.
    for block, got, ref in zip(scores.split(512, 1), out.squeeze(2).split(512, 1),
                               expected.squeeze(2).split(512, 1)):
        ordered = got.sort(-1).values
        if (ordered[..., 1:] <= ordered[..., :-1]).any() or (got < 0).any() or (got >= n).any():
            raise AssertionError("duplicate or out-of-window index")
        actual = block.gather(-1, got.long()).sort(-1).values
        wanted = block.gather(-1, ref.long()).sort(-1).values
        torch.testing.assert_close(actual, wanted, atol=0, rtol=0)

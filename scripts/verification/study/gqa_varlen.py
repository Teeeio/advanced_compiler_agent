"""GQAVarlenFwdOp: packed 512-query sequences, FP16/BF16 and D <= 128.

No FP8, rotary embeddings, sinks or long queries in this subset. Use both
prefix-sum inputs on device for the row gathers and bottom-right mask.
"""
from itertools import accumulate

OP = "GQAVarlenFwdOp"
CASES = {
    f"{label}-{dtype}": dict(
        shape=[len(lengths) * 512, heads, d], other_shape=[sum(lengths), 8, d],
        kv_lengths=lengths, window=window, dtype=dtype, backend="torch",
    )
    for label, heads, d, lengths, window in (
        ("llama-8b-uniform", 32, 128, [512] * 4, -1),
        ("llama-8b-q-lt-kv", 32, 128, [1024, 2048], -1),
        ("llama-70b-q-lt-kv", 64, 128, [1024, 2048], -1),
        ("gpt-oss-uniform", 64, 64, [512] * 4, -1),
        ("gpt-oss-q-lt-kv", 64, 64, [1024, 2048], -1),
        ("llama-8b-short-w256", 32, 128, [512] * 4, 256),
        ("llama-70b-short-w256", 64, 128, [512] * 4, 256),
    )
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    total, h, d = cfg["shape"]
    hk = cfg["other_shape"][1]
    groups = h // hk
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    q, k, v = (torch.randn(cfg[name], dtype=dtype, generator=gen, device="cpu")
               for name in ("shape", "other_shape", "other_shape"))
    cu_q = torch.arange(0, total + 1, 512, dtype=torch.int32)
    cu_kv = torch.tensor(list(accumulate(cfg["kv_lengths"], initial=0)), dtype=torch.int32)
    expected = torch.empty_like(q)
    zeroed = torch.empty_like(q)
    # Slice the source's FP32 materialized reference by KV head. Each query
    # group sees exactly its request's keys, including the inclusive left edge.
    for i, length in enumerate(cfg["kv_lengths"]):
        qs = slice(int(cu_q[i]), int(cu_q[i + 1]))
        ks = slice(int(cu_kv[i]), int(cu_kv[i + 1]))
        query_pos = torch.arange(512)[:, None] + length - 512
        key_pos = torch.arange(length)
        hidden = key_pos > query_pos
        if cfg["window"] >= 0:
            hidden |= key_pos < query_pos - cfg["window"]
        # With Q zeroed, all visible logits are zero in every head.
        control = torch.zeros(512, length).masked_fill_(hidden, -torch.inf).softmax(-1)
        for j in range(hk):
            heads = slice(j * groups, (j + 1) * groups)
            x = q[qs, heads].transpose(0, 1).float()
            key, value = k[ks, j].float(), v[ks, j].float()
            scores = (x @ key.T) * d**-0.5
            weights = scores.masked_fill_(hidden, -torch.inf).softmax(-1)
            expected[qs, heads] = (weights @ value).transpose(0, 1)
            zeroed[qs, heads] = (control @ value)[:, None]
    tol = .001 if dtype == torch.float16 else .01
    if torch.allclose(zeroed, expected, atol=tol, rtol=tol):
        raise AssertionError("query-zeroed control was accepted")
    return (q, k, v, cu_q, cu_kv), expected


def variants(case):
    return {
        "torch_softmax": "按请求和查询块执行分组注意力，先归一化概率再乘 V",
        "torch_late_div": "按请求和查询块计算稳定指数，先乘 V 再除以行和",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, h, d = cfg["shape"]
    hk = cfg["other_shape"][1]
    groups = h // hk

    def run(q, k, v, cu_q, cu_kv):
        q_rows = torch.arange(512, dtype=torch.int32, device=q.device)
        parts = []
        for i, length in enumerate(cfg["kv_lengths"]):
            # Fixed segment sizes are from the workload. Read actual offsets
            # and the end-aligned position from device tensors without .item().
            q_ids = cu_q[i:i + 1] + q_rows
            k_rows = torch.arange(length, dtype=torch.int32, device=q.device)
            k_ids = cu_kv[i:i + 1] + k_rows
            q_pos = cu_kv[i + 1:i + 2] - (cu_q[i + 1:i + 2] - q_ids)
            hidden = k_ids[None, :] > q_pos[:, None]
            if cfg["window"] >= 0:
                hidden = hidden | (k_ids[None, :] < q_pos[:, None] - cfg["window"])
            x = q.index_select(0, q_ids).transpose(0, 1).float()
            key, value = (t.index_select(0, k_ids).transpose(0, 1).float() for t in (k, v))
            # At most 16M FP32 logits per block, without splitting the softmax axis.
            step = min(512, (1 << 24) // (h * length))
            for start in range(0, 512, step):
                rows = slice(start, start + step)
                query = x[:, rows].reshape(hk, groups * step, d)
                scores = torch.bmm(query, key.transpose(1, 2)).mul_(d**-0.5)
                scores.view(h, step, length).masked_fill_(hidden[rows], -torch.inf)
                if variant == "torch_softmax":
                    y = torch.bmm(scores.softmax(-1), value)
                else:
                    weights = (scores - scores.amax(-1, keepdim=True)).exp()
                    y = torch.bmm(weights, value) / weights.sum(-1, keepdim=True)
                parts.append(y.view(h, step, d).transpose(0, 1).to(q.dtype))
        return torch.cat(parts, dim=0)

    return run


def check(out, expected):
    import torch

    # Varlen has a tighter BF16 tolerance than dense forward.
    tol = 1e-3 if expected.dtype == torch.float16 else 1e-2
    if out.shape != expected.shape:
        raise AssertionError("packed output shape mismatch")
    for a, b in zip(out.flatten().split(1 << 20), expected.flatten().split(1 << 20), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol, equal_nan=True)

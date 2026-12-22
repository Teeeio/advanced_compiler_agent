"""MLADenseBwdOp: original DS-v2-lite 3072-token causal case.

Use the GPU-tree CPU oracle's natural-log LSE and 1024-row dK/dV accumulation
order. Split independent heads to bound memory, keeping all 3072 keys per row.
"""

OP = "MLADenseBwdOp"
CASES = {
    "ds-v2-lite-3k-bfloat16": dict(shape=[4, 3072, 16, 192], other_shape=[4, 3072, 16, 128],
                                  dtype="bfloat16", backend="torch")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    scale = d**-0.5
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v, do = (torch.randn(cfg[key], device="cpu", dtype=torch.bfloat16, generator=gen)
                   for key in ("shape", "shape", "other_shape", "other_shape"))
    o = torch.empty_like(do)
    lse = torch.empty(b, h, s, dtype=torch.float32)
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    pos = torch.arange(s)
    # TileOPs/workloads/attention/mla.py::_request_slabs and mla_bwd_reference.
    # The same FP32 probabilities serve the saved forward and recomputed gradient.
    for i in range(b):
        for j in range(0, h, 2):
            heads = slice(j, j + 2)
            key, value = k[i, :, heads].float(), v[i, :, heads].float()
            grad_k, grad_v = torch.zeros_like(key), torch.zeros_like(value)
            for first in range(0, s, 1024):
                rows = slice(first, first + 1024)
                query, delta = q[i, rows, heads].float(), do[i, rows, heads].float()
                scores = torch.einsum("shd,nhd->hsn", query, key) * scale
                scores.masked_fill_(pos[None, :] > pos[rows, None], -torch.inf)
                norm = scores.logsumexp(-1, keepdim=True)
                lse[i, heads, rows] = norm[..., 0]
                probs = (scores - norm).exp()
                o[i, rows, heads] = torch.einsum("hsn,nhd->shd", probs, value)
                dp = torch.einsum("shd,nhd->hsn", delta, value)
                ds = probs * (dp - (probs * dp).sum(-1, keepdim=True))
                grad_v += torch.einsum("hsn,shd->nhd", probs, delta)
                grad_k += torch.einsum("hsn,shd->nhd", ds, query)
                dq[i, rows, heads] = torch.einsum("hsn,nhd->shd", ds, key) * scale
            dk[i, :, heads] = grad_k * scale
            dv[i, :, heads] = grad_v
    # The source first-input-zeroed control sets dO=0, giving all-zero gradients.
    if all(torch.allclose(torch.zeros_like(block), block, atol=.016, rtol=.016)
           for grad in (dq, dk, dv) for block in grad.flatten().split(1 << 20)):
        raise AssertionError("MLA first-input-zeroed control was accepted")
    return (do, q, k, v, o, lse), (dq, dk, dv)


def variants(case):
    return {
        "torch_softmax": "按头分块重算因果 softmax，在 FP32 计算 dQ、dK、dV",
        "torch_saved_lse": "按头分块，以前向自然对数 LSE 恢复概率，保留完整键序列",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    scale = d**-0.5

    def run(do, q, k, v, o, lse):
        # The original reference uses FP32 sum(P*dP), independent of rounded O.
        # Each score matrix covers two heads (72 MiB). Write contiguous head
        # blocks first, then restore BSHD order inside each timed invocation.
        dq, dk, dv = (t.new_empty((b, h, s, t.size(-1))) for t in (q, k, v))
        pos = torch.arange(s, dtype=torch.int32, device=q.device)
        hidden = pos[None, :] > pos[:, None]
        for i in range(b):
            for j in range(0, h, 2):
                heads = slice(j, j + 2)
                x, key, value, delta = (t[i, :, heads].transpose(0, 1).float() for t in (q, k, v, do))
                scores = torch.bmm(x, key.transpose(1, 2)).mul_(scale)
                scores.masked_fill_(hidden, -torch.inf)
                if variant == "torch_softmax":
                    p = scores.softmax(-1)
                else:
                    p = (scores - lse[i, heads, :, None]).exp()
                dp = torch.bmm(delta, value.transpose(1, 2))
                ds = p * (dp - (dp * p).sum(-1, keepdim=True))
                dq[i, heads] = torch.bmm(ds, key).mul_(scale).to(q.dtype)
                dk[i, heads] = torch.bmm(ds.transpose(1, 2), x).mul_(scale).to(k.dtype)
                dv[i, heads] = torch.bmm(p.transpose(1, 2), delta).to(v.dtype)
                del scores, p, dp, ds
        return tuple(t.transpose(1, 2).contiguous() for t in (dq, dk, dv))

    return run


def check(out, expected):
    import torch

    # BF16 _tolerance from operators/MLADenseBwdOp/tests/test_mla_dense_bwd.py.
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape:
            raise AssertionError("MLADenseBwd gradient shape mismatch")
        for a, b in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, atol=.016, rtol=.016, equal_nan=True)

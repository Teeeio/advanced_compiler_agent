"""GQADenseBwdOp. Short causal cases only, with FP32 autograd as the CPU oracle."""

OP = "GQADenseBwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[b, 512, h, 128], other_shape=[b, 512, hk, 128],
                             dtype=dtype, backend="torch")
    for label, b, h, hk in (
        ("llama-8b-short", 4, 32, 8),
        ("llama-70b-short", 2, 64, 8),
        ("llama-8b-short-mha", 4, 32, 32),
        ("llama-70b-short-mha", 2, 64, 64),
    )
    for dtype in ("float16", "bfloat16")
}


def _tolerance(dtype):
    import torch

    # dense_bwd.py: D=128, S divisible by 128, no window and no softcap.
    return dict(atol=.005, rtol=.001) if dtype == torch.float16 else dict(atol=.016, rtol=.016)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    groups = h // cfg["other_shape"][2]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    q, k, v, do = (torch.randn(cfg[name], generator=gen, dtype=dtype, device="cpu")
                   for name in ("shape", "other_shape", "other_shape", "shape"))
    o = torch.empty_like(q)
    lse = torch.empty(b, h, s, dtype=torch.float32)
    grads = tuple(torch.empty_like(t) for t in (q, k, v))
    mask = torch.ones(s, s, dtype=torch.bool).triu(1)
    # Independent requests can be differentiated separately. This keeps the
    # expanded KV and autograd intermediates to one batch item at a time.
    with torch.enable_grad():
        for i in range(b):
            x, key, value = (t[i].float().requires_grad_() for t in (q, k, v))
            keys, values = (t.repeat_interleave(groups, 1).transpose(0, 1) for t in (key, value))
            logits = (x.transpose(0, 1) @ keys.transpose(1, 2)) * d**-0.5
            scores = logits.masked_fill(mask, -torch.inf)
            y = (scores.softmax(-1) @ values).transpose(0, 1)
            o[i] = y.detach()
            lse[i] = scores.detach().logsumexp(-1)
            derivative = torch.autograd.grad(y, (x, key, value), do[i].float())
            for dest, grad in zip(grads, derivative, strict=True):
                dest[i] = grad
    # The source output-gradient-zeroed control gives identically zero dQ/dK/dV.
    if all(torch.allclose(torch.zeros_like(g), g, **_tolerance(dtype)) for g in grads):
        raise AssertionError("output-gradient-zeroed control was accepted")
    return (do, q, k, v, o, lse), grads


def variants(case):
    return {
        "torch_softmax": "分组重算 FP32 softmax 和梯度，按 KV 头合并 dK、dV",
        "torch_saved_lse": "使用前向自然对数 LSE 恢复概率，避免再次做 softmax 归约",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    hk = cfg["other_shape"][2]
    grouped = h // hk * s
    step = (1 << 24) // (h * s * s)

    def run(do, q, k, v, o, lse):
        # As in ref_program, do not derive the softmax derivative from rounded O.
        # Sum P*dP in FP32. Stacking query groups also reduces dK/dV within BMM.
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        positions = torch.arange(s, dtype=torch.int32, device=q.device)
        mask = positions[None] > positions[:, None]
        for i in range(0, b, step):
            rows = slice(i, i + step)
            x, delta = (t[rows].transpose(1, 2).reshape(-1, grouped, d).float() for t in (q, do))
            key, value = (t[rows].transpose(1, 2).reshape(-1, s, d).float() for t in (k, v))
            scores = torch.bmm(x, key.transpose(1, 2)).mul_(d**-0.5)
            scores.view(-1, s, s).masked_fill_(mask, -torch.inf)
            normalizer = lse[rows].reshape(-1, grouped, 1)
            empty = normalizer == -torch.inf
            if variant == "torch_softmax":
                p = scores.softmax(-1)
            else:
                p = (scores - normalizer.masked_fill(empty, 0.)).exp()
            delta = delta.masked_fill(empty, 0.)
            dp = torch.bmm(delta, value.transpose(1, 2))
            ds = p * (dp - (dp * p).sum(-1, keepdim=True)) * d**-0.5
            dq[rows] = torch.bmm(ds, key).view(-1, h, s, d).transpose(1, 2).to(q.dtype)
            dk[rows] = torch.bmm(ds.transpose(1, 2), x).view(-1, hk, s, d).transpose(1, 2).to(k.dtype)
            dv[rows] = torch.bmm(p.transpose(1, 2), delta).view(-1, hk, s, d).transpose(1, 2).to(v.dtype)
        return dq, dk, dv

    return run


def check(out, expected):
    import torch

    tolerance = _tolerance(expected[0].dtype)
    for got, target in zip(out, expected, strict=True):
        if got.shape != target.shape:
            raise AssertionError("gradient shape mismatch")
        for a, b in zip(got.flatten().split(1 << 20), target.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, equal_nan=True, **tolerance)

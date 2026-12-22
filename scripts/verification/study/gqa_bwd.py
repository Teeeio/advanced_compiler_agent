"""GQABwdOp, historical S=512 cases. Q comes first, and the saved LSE is base 2."""
import math

OP = "GQABwdOp"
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

    rtol = .001 if dtype == torch.float16 else .016
    return dict(atol=max(.005, rtol), rtol=rtol)


def inputs(case, seed):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    cfg = CASES[case]
    batch, s, h, d = cfg["shape"]
    hk = cfg["other_shape"][2]
    g = h // hk
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    q, k, v, do = (torch.randn(cfg[key], dtype=dtype, generator=gen, device="cpu")
                   for key in ("shape", "other_shape", "other_shape", "shape"))
    o = torch.empty_like(q)
    lse = torch.empty(batch, h, s, dtype=torch.float32)
    grads = tuple(torch.empty_like(t) for t in (q, k, v))
    hidden = torch.ones(s, s, dtype=torch.bool).triu(1)
    control_rejected = False
    # Slice on independent head groups, retaining every key and all queries
    # for each shared KV gradient. Match GQABwdWorkload's Math SDPA backward.
    for b in range(batch):
        for start in range(0, h, 16):
            qs = slice(start, start + 16)
            ks = slice(start // g, (start + 16) // g)
            x, key, value = (t[b:b+1, :, heads].transpose(1, 2)
                             for t, heads in ((q, qs), (k, ks), (v, ks)))
            o[b, :, qs] = sdpa(x, key, value, is_causal=True, enable_gqa=True)[0].transpose(0, 1)
            scores = (x.float() @ key.repeat_interleave(g, 1).float().transpose(-1, -2)) * d**-0.5
            lse[b, qs] = scores[0].masked_fill_(hidden, -torch.inf).logsumexp(-1) * math.log2(math.e)
            grad = do[b:b+1, :, qs].transpose(1, 2).float()
            with torch.enable_grad(), sdpa_kernel(backends=[SDPBackend.MATH]):
                for zero in (False, True):
                    # The official first-input-zeroed control removes Q, not dO.
                    args = tuple(t.float().requires_grad_() for t in
                                 (torch.zeros_like(x) if zero else x, key, value))
                    y = sdpa(*args, is_causal=True, enable_gqa=True)
                    parts = torch.autograd.grad(y, args, grad)
                    for dest, heads, part in zip(grads, (qs, ks, ks), parts, strict=True):
                        target = dest[b, :, heads]
                        result = part[0].transpose(0, 1).to(dtype)
                        if zero:
                            control_rejected |= not torch.allclose(result, target, **_tolerance(dtype))
                        else:
                            target.copy_(result)
    if not control_rejected:
        raise AssertionError("GQABwd first-input-zeroed control was accepted")
    return (q, k, v, o, do, lse), grads


def variants(case):
    return {
        "torch_softmax": "按 KV 头分组合并查询行，重算因果 softmax 和三个梯度",
        "torch_log2_lse": "使用保存的以 2 为底的 LSE 恢复概率，按组归并共享的 dK 和 dV",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    hk = cfg["other_shape"][2]
    grouped = (h // hk) * s

    def run(q, k, v, o, do, lse):
        # Like the FP32 reference, use sum(P*dP) instead of the rounded O.
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        row = torch.arange(s, device=q.device, dtype=torch.int32)
        hidden = row[None, :] > row[:, None]
        for i in range(b):
            x, delta = (t[i].transpose(0, 1).reshape(hk, grouped, d).float() for t in (q, do))
            key, value = (t[i].transpose(0, 1).float() for t in (k, v))
            scores = torch.bmm(x, key.transpose(1, 2)).mul_(d**-0.5)
            scores.view(h, s, s).masked_fill_(hidden, -torch.inf)
            if variant == "torch_softmax":
                p = scores.softmax(-1)
            else:
                log_norm = lse[i].reshape(hk, grouped, 1) * math.log(2.)
                p = (scores - log_norm).exp()
            dp = torch.bmm(delta, value.transpose(1, 2))
            ds = p * (dp - (p * dp).sum(-1, keepdim=True)) * d**-0.5
            dq[i] = torch.bmm(ds, key).view(h, s, d).transpose(0, 1).to(q.dtype)
            dk[i] = torch.bmm(ds.transpose(1, 2), x).transpose(0, 1).to(k.dtype)
            dv[i] = torch.bmm(p.transpose(1, 2), delta).transpose(0, 1).to(v.dtype)
        return dq, dk, dv

    return run


def check(out, expected):
    import torch

    tol = _tolerance(expected[0].dtype)
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape:
            raise AssertionError("GQABwd gradient shape mismatch")
        for a, b in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, equal_nan=True, **tol)

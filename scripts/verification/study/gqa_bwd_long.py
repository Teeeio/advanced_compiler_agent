"""S=2048 causal attention. Compare softmax recomputation with saved LSE."""
import math

if __package__:
    from .gqa_bwd import OP, check, variants, _tolerance
else:
    from gqa_bwd import OP, check, variants, _tolerance

CASES = {
    f"{label}-{dtype}": dict(shape=[b, 2048, h, 128], other_shape=[b, 2048, hk, 128],
                             dtype=dtype, backend="torch", large=True)
    for label, b, h, hk in (("llama-8b-long", 2, 32, 8), ("llama-70b-long", 1, 64, 8),
                             ("llama-8b-long-mha", 2, 32, 32), ("llama-70b-long-mha", 1, 64, 64))
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed, dense=False):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa

    cfg = CASES[case]
    batch, s, h, d = cfg["shape"]
    g = h // cfg["other_shape"][2]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v, do = (torch.randn(cfg[key], dtype=dtype, generator=gen, device="cpu")
                   for key in ("shape", "other_shape", "other_shape", "shape"))
    o = torch.empty_like(q)
    lse = torch.empty(batch, h, s, dtype=torch.float32)
    grads = tuple(torch.empty_like(t) for t in (q, k, v))
    mask = torch.ones(s, s, dtype=torch.bool).triu(1)
    rejected = False
    # Keep complete KV groups together. Slice independent heads only.
    for b in range(batch):
        for start in range(0, h, 16):
            qs = slice(start, start + 16)
            ks = slice(start // g, (start + 16) // g)
            x, key, value = (t[b:b+1, :, heads].transpose(1, 2)
                             for t, heads in ((q, qs), (k, ks), (v, ks)))
            grad = do[b:b+1, :, qs].transpose(1, 2).float()
            if not dense:
                o[b, :, qs] = sdpa(x, key, value, is_causal=True, enable_gqa=True)[0].transpose(0, 1)
            with torch.enable_grad(), sdpa_kernel(backends=[SDPBackend.MATH]):
                args = tuple(t.float().requires_grad_() for t in (x, key, value))
                keys = args[1].repeat_interleave(g, 1)
                score = (args[0] @ keys.transpose(-1, -2) * d**-0.5).masked_fill(mask, -torch.inf)
                lse[b, qs] = score[0].detach().logsumexp(-1)
                if dense:
                    y = score.softmax(-1) @ args[2].repeat_interleave(g, 1)
                    o[b, :, qs] = y[0].detach().transpose(0, 1)
                else:
                    lse[b, qs].mul_(math.log2(math.e))
                    y = sdpa(*args, is_causal=True, enable_gqa=True)
                parts = torch.autograd.grad(y, args, grad)
                # The first input is dO for Dense, Q for Math SDPA.
                if dense:
                    control = tuple(torch.zeros_like(p) for p in parts)
                else:
                    alt = (torch.zeros_like(args[0], requires_grad=True), *args[1:])
                    zero_q = sdpa(*alt, is_causal=True, enable_gqa=True)
                    control = torch.autograd.grad(zero_q, alt, grad)
                for dest, heads, part, zero in zip(grads, (qs, ks, ks), parts, control, strict=True):
                    dest[b, :, heads] = part[0].transpose(0, 1)
                    rejected |= not torch.allclose(part.to(dtype), zero.to(dtype), **_tolerance(dtype))
    if not rejected:
        raise AssertionError("first-input-zeroed control was accepted")
    return ((do, q, k, v, o, lse) if dense else (q, k, v, o, do, lse)), grads


def build(case, variant, dense=False):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    hk = cfg["other_shape"][2]
    groups = h // hk
    if variant not in ("torch_softmax", "torch_saved_lse" if dense else "torch_log2_lse"):
        raise ValueError(variant)

    def run(*args):
        if dense:
            do, q, k, v, o, lse = args
        else:
            q, k, v, o, do, lse = args
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        axis = torch.arange(s, dtype=torch.int32, device=q.device)
        mask = axis[None, :] > axis[:, None]
        for i in range(b):
            x, delta = (t[i].transpose(0, 1).reshape(hk, groups*s, d).float() for t in (q, do))
            key, value = (t[i].transpose(0, 1).float() for t in (k, v))
            scores = torch.bmm(x, key.transpose(1, 2)).mul_(d**-0.5)
            scores.view(h, s, s).masked_fill_(mask, -torch.inf)
            if variant == "torch_softmax":
                p = scores.softmax(-1)
            else:
                norm = lse[i].reshape(hk, groups*s, 1)
                p = (scores - (norm if dense else norm * math.log(2.))).exp()
            dp = torch.bmm(delta, value.transpose(1, 2))
            ds = p * (dp - (p * dp).sum(-1, keepdim=True)) * d**-0.5
            dq[i] = torch.bmm(ds, key).view(h, s, d).transpose(0, 1).to(q.dtype)
            dk[i] = torch.bmm(ds.transpose(1, 2), x).transpose(0, 1).to(k.dtype)
            dv[i] = torch.bmm(p.transpose(1, 2), delta).transpose(0, 1).to(v.dtype)
        return dq, dk, dv

    return run

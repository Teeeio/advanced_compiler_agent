"""Dense causal GQA, excluding prefill-scaled-float8_e4m3fn on 910B2C.

The independent CPU reference visits each KV head once. Both measured arms
fold the associated query heads into the row dimension instead of copying KV.
"""
OP = "GQADenseFwdOp"
_BOTH = ("float16", "bfloat16")
CASES = {
    f"{label}-{dtype}": dict(
        shape=[batch, queries, heads, dim], other_shape=[batch, length, kv, dim],
        dtype=dtype, backend="torch", softcap=cap, rotary=rotary,
    )
    for label, batch, queries, length, heads, kv, dim, cap, rotary, types in (
        ("llama-8b-4k", 32, 1, 4096, 32, 8, 128, 0, 0, _BOTH),
        ("llama-8b-32k", 8, 1, 32768, 32, 8, 128, 0, 0, _BOTH),
        ("llama-70b-4k", 16, 1, 4096, 64, 8, 128, 0, 0, _BOTH),
        ("llama-70b-32k", 4, 1, 32768, 64, 8, 128, 0, 0, _BOTH),
        ("llama-8b-softcap", 32, 1, 4096, 32, 8, 128, 50., 0, ("float16",)),
        *((f"qwen3-30b-{n}k", 1, 1, n * 1024, 32, 4, 128, 0, 0, ("float16",))
          for n in (1, 4, 8, 16, 32, 64, 128, 256)),
        ("falcon-7b-2k", 32, 1, 2048, 71, 1, 64, 0, 0, ("bfloat16",)),
        ("starcoder-8k", 16, 1, 8192, 48, 1, 128, 0, 0, ("float16",)),
        ("starcoderbase-3b-8k", 16, 1, 8192, 22, 1, 128, 0, 0, ("bfloat16",)),
        ("gemma-2b-8k-bs1", 1, 1, 8192, 8, 1, 256, 0, 0, _BOTH),
        ("gemma-2b-8k-b16", 16, 1, 8192, 8, 1, 256, 0, 0, _BOTH),
        ("prefill-rope", 1, 256, 1792, 8, 2, 128, 0, 64, _BOTH),
        ("qwen3-8b-chunked-prefill", 1, 128, 2048, 32, 8, 128, 0, 0, ("bfloat16",)),
        ("qwen3-8b-chunked-b8", 8, 128, 2048, 32, 8, 128, 0, 0, ("bfloat16",)),
    )
    for dtype in types
}


def _neox(x, cos, sin):
    import torch

    half = cos.size(-1)
    left, right = x[..., :half].float(), x[..., half:2 * half].float()
    # Query positions are the rightmost S_q positions of the KV sequence.
    c, s = (t[-x.size(1):, None, :].float() for t in (cos, sin))
    rotated = torch.cat((left * c - right * s, right * c + left * s), dim=-1)
    return torch.cat((rotated.to(x.dtype), x[..., 2 * half:]), dim=-1)


def make_inputs(cfg, seed, with_lse):
    import torch

    b, sq, h, d = cfg["shape"]
    _, sk, hk, _ = cfg["other_shape"]
    dtype = getattr(torch, cfg["dtype"])
    # Decode/PrefillWorkload samples directly in T. WithLSECall materializes FP32 then casts.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(shape, device="cpu", generator=gen,
                           dtype=torch.float32 if with_lse else dtype).to(dtype)
               for shape in (cfg["shape"], cfg["other_shape"], cfg["other_shape"]))
    args = q, k, v
    if cfg["rotary"]:
        angles = torch.randn(sk, cfg["rotary"] // 2, generator=gen, device="cpu") * .1
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
        args += (cos, sin)
        q, k = _neox(q, cos, sin), _neox(k, cos, sin)
    out = torch.empty_like(q)
    if with_lse:
        lse = torch.empty((b, h, sq), dtype=torch.float32, device="cpu")
    groups = h // hk
    for batch in range(b):
        for head in range(hk):
            heads = slice(head * groups, (head + 1) * groups)
            key, value = k[batch, :, head].float(), v[batch, :, head].float()
            for start in range(0, sq, 256):
                rows = slice(start, start + 256)
                query = q[batch, rows, heads].transpose(0, 1).float()
                scores = (query @ key.T) * d**-0.5
                if cap := cfg["softcap"]:
                    scores = cap * (scores / cap).tanh()
                if sq > 1:
                    pos = torch.arange(query.size(1)) + start + sk - sq
                    scores.masked_fill_(torch.arange(sk) > pos[:, None], -torch.inf)
                if with_lse:
                    lse[batch, heads, rows] = scores.logsumexp(-1)
                out[batch, rows, heads] = (scores.softmax(-1) @ value).transpose(0, 1)
    return args, (out, lse) if with_lse else out


def inputs(case, seed):
    return make_inputs(CASES[case], seed, False)


def variants(case):
    return {
        "torch_softmax": "按 KV 头合并查询行，FP32 softmax 后乘 V",
        "torch_late_div": "按 KV 头合并查询行，减最大值后取指数，先乘 V 再除以行和",
    }


def make_kernel(cfg, variant, with_lse):
    import torch

    if variant not in variants(None):
        raise ValueError(variant)
    batch, sq, h, d = cfg["shape"]
    _, sk, hk, _ = cfg["other_shape"]
    groups = h // hk
    # Limit FP32 KV casts to 32M elements each (or one full batch item for
    # very long decode), and score blocks to 16M elements. No KV-axis split.
    bstep = min(batch, max(1, (1 << 25) // (sk * hk * d)))
    qstep = min(sq, max(1, (1 << 24) // (bstep * h * sk)))

    def run(q, k, v, cos=None, sin=None):
        if cfg["rotary"]:
            q, k = _neox(q, cos, sin), _neox(k, cos, sin)
        # A single decode query is aligned with the final key, so all keys are visible.
        if sq > 1:
            pos = torch.arange(sq, dtype=torch.int32, device=q.device) + (sk - sq)
            mask = torch.arange(sk, dtype=torch.int32, device=q.device) > pos[:, None]
        out = torch.empty_like(q)
        if with_lse:
            lse = torch.empty((batch, h, sq), dtype=torch.float32, device=q.device)
        for first in range(0, batch, bstep):
            bs = slice(first, first + bstep)
            b = q[bs].size(0)
            key, value = (x[bs].transpose(1, 2).reshape(b * hk, sk, d).float() for x in (k, v))
            for start in range(0, sq, qstep):
                rows = slice(start, start + qstep)
                n = min(sq - start, qstep)
                query = q[bs, rows].transpose(1, 2).reshape(b * hk, groups * n, d).float()
                scores = torch.bmm(query, key.transpose(1, 2)).mul_(d**-0.5)
                if cap := cfg["softcap"]:
                    scores = cap * (scores / cap).tanh()
                if sq > 1:
                    scores.view(-1, n, sk).masked_fill_(mask[rows], -torch.inf)
                if variant == "torch_softmax":
                    if with_lse:
                        stats = scores.logsumexp(-1)
                    y = torch.bmm(scores.softmax(-1), value)
                else:
                    peak = scores.amax(-1, keepdim=True)
                    weights = (scores - peak).exp()
                    total = weights.sum(-1, keepdim=True)
                    if with_lse:
                        stats = peak + total.log()
                    y = torch.bmm(weights, value) / total
                out[bs, rows] = y.view(b, h, n, d).transpose(1, 2).to(q.dtype)
                if with_lse:
                    lse[bs, :, rows] = stats.view(b, h, n)
        return (out, lse) if with_lse else out

    return run


def build(case, variant):
    return make_kernel(CASES[case], variant, False)


def check_tensor(out, expected, dtype):
    import torch

    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[dtype]
    if out.shape != expected.shape:
        raise AssertionError("GQA output shape mismatch")
    # Match workloads.numerics._assert_close_in_blocks for long prefills.
    for a, b in zip(out.flatten().split(1 << 20), expected.flatten().split(1 << 20), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol, equal_nan=True)


def check(out, expected):
    check_tensor(out, expected, expected.dtype)

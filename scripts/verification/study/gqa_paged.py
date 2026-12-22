"""GQAPagedFwdOp read-only decode. Restrict to one query per request, 16-bit
storage, full attention window and <=512 MiB combined physical KV pools."""
import random
from zlib import crc32

OP = "GQAPagedFwdOp"
_FP16 = ("float16",)
CASES = {
    f"{label}-{dtype}-{dtype}": dict(
        shape=[batch * width, page, 8, dim], other_shape=[batch, heads, dim],
        width=width, length=length, dtype=dtype, backend="torch", rope=rope,
        sinks=sinks, softcap=cap,
    )
    for label, batch, heads, dim, page, width, length, rope, sinks, cap, types in (
        ("llama-8b-p64", 32, 32, 128, 64, 64, 4096, False, False, 0, _FP16),
        ("llama-8b-b64-p64", 64, 32, 128, 64, 32, 2048, False, False, 0, _FP16),
        ("llama-70b-p64", 8, 64, 128, 64, 64, 4096, False, False, 0, _FP16),
        ("llama-8b-p256", 32, 32, 128, 256, 16, 4096, False, False, 0, _FP16),
        ("llama-70b-p256", 8, 64, 128, 256, 16, 4096, False, False, 0, _FP16),
        ("llama-405b-p256", 4, 128, 128, 256, 16, 4096, False, False, 0, _FP16),
        ("llama-8b-p16", 32, 32, 128, 16, 256, 4096, False, False, 0, _FP16),
        ("llama-8b-b64-p16", 64, 32, 128, 16, 128, 2048, False, False, 0, _FP16),
        ("llama-70b-p16", 8, 64, 128, 16, 256, 4096, False, False, 0, _FP16),
        ("llama-8b-p64-cut", 32, 32, 128, 64, 64, 4001, False, False, 0, _FP16),
        ("llama-8b-p256-cut", 32, 32, 128, 256, 16, 4001, False, False, 0, _FP16),
        ("llama-8b-rope-decode", 8, 32, 128, 64, 64, 4096, True, False, 0, ("float16", "bfloat16")),
        ("gpt-oss-sink-decode", 8, 64, 64, 64, 32, 2048, False, True, 0, ("bfloat16",)),
        ("llama-8b-p64-softcap", 32, 32, 128, 64, 64, 4096, False, False, 50., _FP16),
    )
    for dtype in types
}


def _rotate(x, cos, sin):
    import torch

    # The decode entries use full-width NeoX, accumulated in FP32.
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    pages, page, hk, d = cfg["shape"]
    b, h, _ = cfg["other_shape"]
    width = cfg["width"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(cfg["other_shape"], generator=gen, dtype=torch.float32).to(dtype)
    k, v = (torch.empty(cfg["shape"], dtype=dtype) for _ in range(2))
    for x in (k, v):
        for part in x.flatten().split(1 << 24):
            part.copy_(torch.randn(part.shape, generator=gen, dtype=torch.float32))
    rng = random.Random(1235 ^ crc32(f"{OP}:page_table".encode()))
    table = torch.tensor(rng.sample(range(pages), b * width), dtype=torch.int32).view(b, width)
    lengths = torch.full((b,), cfg["length"], dtype=torch.int32)
    cu = torch.arange(b + 1, dtype=torch.int32)
    args = q, k, v, table, lengths, cu
    if cfg["rope"]:
        # GQAPagedCall replaces both random tables with a private rotation stream.
        g = torch.Generator().manual_seed(1235 ^ crc32(b"GQAPagedCall:rope"))
        angle = torch.rand((cfg["length"], d // 2), generator=g) * (2 * torch.pi)
        cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
        args += (cos, sin)
    if cfg["sinks"]:
        sinks = torch.randn(h, generator=gen, dtype=torch.float32)
        args += (sinks,)
    ref = torch.empty_like(q)
    for i, length in enumerate(lengths.tolist()):
        ids = table[i, :(length + page - 1) // page].long()
        key, value = (x[ids].flatten(0, 1)[:length].float() for x in (k, v))
        query = q[i].float()
        if cfg["rope"]:
            query = _rotate(query, cos[length - 1].float(), sin[length - 1].float())
            key = _rotate(key, cos[:length, None].float(), sin[:length, None].float())
        scores = torch.einsum("hgd,nhd->hgn", query.view(hk, h // hk, d), key) * d**-0.5
        if cap := cfg["softcap"]:
            scores = cap * (scores / cap).tanh()
        if cfg["sinks"]:
            scores = torch.cat((scores, sinks.view(hk, -1, 1)), -1)
        probs = scores.softmax(-1)[..., :length]
        ref[i] = torch.einsum("hgn,nhd->hgd", probs, value).reshape(h, d)
    # Only the two RoPE cases receive the reference's doubled tolerance.
    ref.rope = cfg["rope"]
    return args, ref


def variants(case):
    return {
        "torch_tokens": "按 token 物理行读取共享 KV，再按组计算注意力",
        "torch_pages": "按整页读取共享 KV，保留每个请求的有效尾页掩码和查询位置",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, page, hk, d = cfg["shape"]
    b, h, _ = cfg["other_shape"]
    width = cfg["width"] * page
    step = max(1, (1 << 24) // (width * hk * d))

    def run(q, k, v, table, lengths, cu, *extras):
        rows = torch.arange(b, dtype=torch.int32, device=q.device)
        request = (rows[:, None] >= cu[1:]).sum(1, dtype=torch.int32)
        pos = lengths.index_select(0, request) + rows - cu[1:].index_select(0, request)
        keys = torch.arange(width, dtype=torch.int32, device=q.device)
        out = torch.empty_like(q)
        for i in range(0, b, step):
            chunk = slice(i, i + step)
            ids = table.index_select(0, request[chunk]).flatten()
            unit = page
            if variant == "torch_tokens":
                ids = (ids[:, None] * page + keys[:page]).flatten()
                unit = 1
            key, value = (x.view(-1, unit * hk * d).index_select(0, ids).view(-1, width, hk, d).float()
                          for x in (k, v))
            query = q[chunk].float()
            if cfg["rope"]:
                cos, sin = (t.float() for t in extras)
                query = _rotate(query, cos.index_select(0, pos[chunk])[:, None],
                                sin.index_select(0, pos[chunk])[:, None])
                key = _rotate(key, cos[:, None], sin[:, None])
            key = key.transpose(1, 2).reshape(-1, width, d)
            value = value.transpose(1, 2).reshape(-1, width, d)
            scores = torch.bmm(query.view(-1, h // hk, d), key.transpose(1, 2)) * d**-0.5
            if cap := cfg["softcap"]:
                scores = cap * (scores / cap).tanh()
            scores = scores.view(-1, h, width).masked_fill(keys > pos[chunk, None, None], -torch.inf)
            if cfg["sinks"]:
                sink = extras[0].view(1, h, 1).expand(len(scores), -1, -1)
                scores = torch.cat((scores, sink), -1)
            probs = scores.softmax(-1)[..., :width].reshape(-1, h // hk, width)
            out[chunk] = torch.bmm(probs, value).view(-1, h, d).to(q.dtype)
        return out

    return run


def check(out, expected):
    import torch

    tol = 1e-3 if expected.dtype == torch.float16 else 1.6e-2
    if expected.rope:
        tol *= 2
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol, equal_nan=True)

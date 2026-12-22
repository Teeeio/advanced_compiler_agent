"""MHADecodePagedWithKVCacheFwdOp. Compare token and page gathers over a shared pool."""
import random
from zlib import crc32

OP = "MHADecodePagedWithKVCacheFwdOp"
CASES = {
    f"{label}-fp16": dict(
        shape=[pool, heads, dim], other_shape=[batch, queries, heads, dim],
        page=page, width=width, length=length, causal=causal, dtype="float16", backend="torch",
    )
    for label, batch, queries, heads, dim, pool, page, width, length, causal in (
        ("serving-p128", 1, 1, 16, 128, 512, 128, 4, 512, False),
        ("serving-b2", 2, 1, 8, 64, 1024, 256, 4, 1024, False),
        ("serving-kv1k", 1, 1, 8, 64, 1024, 256, 4, 1024, False),
        ("serving-kv512", 1, 1, 8, 64, 512, 256, 2, 512, False),
        ("speculative-decode", 2, 4, 8, 64, 1024, 256, 4, 1000, True),
        ("opt-1.3b-b1", 1, 1, 32, 64, 2048, 128, 16, 2048, False),
        ("opt-1.3b-b16", 16, 1, 32, 64, 32768, 128, 16, 2048, False),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    batch, sq, heads, dim = cfg["other_shape"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # MHADecodePagedCall uses Call.materialize, not the standalone workload generator.
    q, k, v = (torch.randn(shape, device="cpu", generator=gen, dtype=torch.float32).half()
               for shape in (cfg["other_shape"], cfg["shape"], cfg["shape"]))
    lengths = torch.full((batch,), cfg["length"], dtype=torch.int32)
    page, width = cfg["page"], cfg["width"]
    pool = range(len(k) // page)
    rng = random.Random(1235 ^ crc32(f"{OP}:block_table".encode()))
    if len(pool) >= batch * width:
        ids = rng.sample(pool, batch * width)
    else:
        ids = [rng.sample(pool, width) for _ in range(batch)]
    table = torch.tensor(ids, dtype=torch.int32).view(batch, width)
    # Reassemble one request at a time, retaining only its actual KV length.
    out = torch.empty_like(q)
    for i, length in enumerate(lengths.tolist()):
        blocks = table[i].tolist()
        key, value = (torch.cat([x[j*page:(j+1)*page] for j in blocks])[:length].float().transpose(0, 1)
                      for x in (k, v))
        scores = (q[i].float().transpose(0, 1) @ key.transpose(1, 2)) * dim**-0.5
        if cfg["causal"]:
            last = torch.arange(sq) + length - sq
            scores.masked_fill_(torch.arange(length) > last[:, None], -torch.inf)
        out[i] = (scores.softmax(-1).nan_to_num(0.) @ value).transpose(0, 1)
    return (q, k, v, lengths, table), out


def variants(case):
    return {
        "torch_tokens": "将物理页号展开到每个 token，再逐行读取 K 和 V",
        "torch_pages": "按物理页一次读取整页 K 和 V，保留每个请求的有效长度和因果掩码",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    batch, sq, h, d = cfg["other_shape"]
    page, width = cfg["page"], cfg["width"]
    length = page * width
    step = max(1, (1 << 24) // (length * h * d))

    def run(q, k, v, lengths, table):
        keys = torch.arange(length, dtype=torch.int32, device=q.device)
        limit = lengths.view(batch, 1, 1)
        if cfg["causal"]:
            limit = limit + torch.arange(sq, dtype=torch.int32, device=q.device).view(1, sq, 1) + 1 - sq
        mask = (keys >= limit).unsqueeze(1)
        out = torch.empty_like(q)
        for start in range(0, batch, step):
            rows = slice(start, start + step)
            ids = table[rows].flatten()
            unit = page
            if variant == "torch_tokens":
                ids = (ids[:, None] * page + keys[:page]).flatten()
                unit = 1
            key, value = (x.view(-1, unit * h * d).index_select(0, ids)
                          .view(-1, length, h, d).transpose(1, 2).float() for x in (k, v))
            query = q[rows].transpose(1, 2).float()
            scores = (query @ key.transpose(2, 3)) * d**-0.5
            probs = scores.masked_fill(mask[rows], -torch.inf).softmax(-1).nan_to_num(0.)
            out[rows] = (probs @ value).transpose(1, 2).to(q.dtype)
        return out

    return run


def check(out, expected):
    import torch

    # MHADecodePagedWorkload.verification requires both checks, in storage dtype.
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)
    cosine = torch.nn.functional.cosine_similarity(out.flatten(1), expected.flatten(1), dim=-1)
    if not cosine.min() > .99:
        raise AssertionError("minimum batch cosine must exceed 0.99")

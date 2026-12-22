"""GQAPagedFwdOp 的长缓存、变长预填充和混合请求。仅收录 16 位输入。"""
import random
from itertools import accumulate
from zlib import crc32

if __package__:
    from .gqa_paged import OP, _rotate, check, variants
else:
    from gqa_paged import OP, _rotate, check, variants

_FP16 = ("float16",)
_BF16 = ("bfloat16",)
CASES = {
    f"{label}-{dtype}-{dtype}": dict(
        shape=[len(q_lens) * width, page, 8, dim], other_shape=[sum(q_lens), heads, dim],
        q_lens=q_lens, cache_lens=kv_lens, width=width, window=window, causal=causal,
        rotary=rotary, sinks=sinks, dtype=dtype, backend="torch", chunks=sum(n > 0 for n in q_lens),
        large=len(q_lens) * width * page * 8 * dim >= 1 << 28,
    )
    for label, q_lens, kv_lens, page, width, heads, dim, window, causal, rotary, sinks, types in (
        ("llama-8b", [512]*8, [4096]*8, 64, 72, 32, 128, -1, True, 0, False, _FP16),
        ("llama-8b-32k-p64", [1]*8, [32768]*8, 64, 512, 32, 128, -1, True, 0, False, _FP16),
        ("llama-8b-serving-step", [1024]+[1]*30+[0], [4096]*32, 64, 64, 32, 128, -1, True, 0, False, _FP16),
        ("llama-8b-sliding-window", [1]*32, [16384]*32, 64, 256, 32, 128, 4096, True, 0, False, _FP16),
        ("llama-8b-noncausal", [256]+[1]*7, [512]*8, 64, 8, 32, 128, -1, False, 0, False, _FP16),
        ("gpt-oss-120b-window", [512]+[1]*14+[0], [2048]*16, 64, 32, 64, 64, 128, True, 0, False, _BF16),
        ("qwen3-ragged-odd", [1000]+[1]*7+[0], [4099]*9, 48, 86, 32, 128, -1, True, 0, False, _BF16),
        ("llama-8b-rope-prefill", [512]*4, [4096]*4, 64, 64, 32, 128, -1, True, 128, False, _FP16+_BF16),
        ("qwen-ragged-rope", [257,1,0,31], [1025,513,0,127], 48, 22, 32, 128, 256, True, 64, False, _FP16+_BF16),
        ("gpt-oss-sink-mixed", [256,1,0,31], [1025,513,0,127], 64, 17, 64, 64, 128, True, 0, True, _BF16),
    )
    for dtype in types
}


def _rope(x, cos, sin):
    import torch

    # 这批清单只有全维 NeoX 和前 64 维相邻通道配对两种布局。
    c, s = cos[:, None].float(), sin[:, None].float()
    r = c.shape[-1] * 2
    if r == x.shape[-1]:
        return _rotate(x, c, s)
    a, b = x[..., :r:2], x[..., 1:r:2]
    rot = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
    return torch.cat((rot, x[..., r:]), -1)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    pages, page, hk, dim = cfg["shape"]
    heads = cfg["other_shape"][1]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(cfg["other_shape"], generator=gen, device="cpu").to(dtype)
    k, v = (torch.empty(cfg["shape"], dtype=dtype, device="cpu") for _ in range(2))
    for x in (k, v):
        for part in x.flatten().split(1 << 24):
            part.copy_(torch.randn(part.shape, generator=gen, device="cpu"))
    rng = random.Random(1235 ^ crc32(f"{OP}:page_table".encode()))
    table = torch.tensor(rng.sample(range(pages), pages), dtype=torch.int32).view(-1, cfg["width"])
    lengths = torch.tensor(cfg["cache_lens"], dtype=torch.int32)
    bounds = list(accumulate(cfg["q_lens"], initial=0))
    cu = torch.tensor(bounds, dtype=torch.int32)
    args = q, k, v, table, lengths, cu
    if cfg["rotary"]:
        g = torch.Generator().manual_seed(1235 ^ crc32(b"GQAPagedCall:rope"))
        angle = torch.rand(max(cfg["cache_lens"]), cfg["rotary"] // 2, generator=g) * (2 * torch.pi)
        cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
        args += (cos, sin)
    if cfg["sinks"]:
        sinks = torch.randn(heads, generator=gen, dtype=torch.float32)
        args += (sinks,)

    ref = torch.empty_like(q)
    for i, (n, length) in enumerate(zip(cfg["q_lens"], cfg["cache_lens"])):
        if n == 0:
            continue
        rows = slice(bounds[i], bounds[i + 1])
        ids = table[i, :(length + page - 1) // page].long()
        key, value = (x[ids].flatten(0, 1)[:length].float() for x in (k, v))
        query = q[rows].float()
        qpos = torch.arange(n) + length - n
        kpos = torch.arange(length)
        if cfg["rotary"]:
            query = _rope(query, cos[qpos], sin[qpos])
            key = _rope(key, cos[:length], sin[:length])
        visible = torch.ones(n, length, dtype=torch.bool)
        if cfg["causal"]:
            visible &= kpos <= qpos[:, None]
        if cfg["window"] >= 0:
            visible &= kpos >= qpos[:, None] - cfg["window"]
        # 按 KV 头独立运行原参考，避免一次性展开 32K 上的全部 K、V 副本。
        group = heads // hk
        for j in range(hk):
            hs = slice(j * group, (j + 1) * group)
            scores = query[:, hs].transpose(0, 1) @ key[:, j].T * dim**-0.5
            scores.masked_fill_(~visible, -torch.inf)
            if cfg["sinks"]:
                scores = torch.cat((scores, sinks[hs, None, None].expand(-1, n, 1)), -1)
            prob = scores.softmax(-1).nan_to_num(0.0)[..., :length]
            ref[rows, hs] = (prob @ value[:, j]).transpose(0, 1).to(dtype)
    ref.rope = bool(cfg["rotary"])
    return args, ref


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, page, hk, dim = cfg["shape"]
    heads = cfg["other_shape"][1]

    def run(q, k, v, table, lengths, cu, *extras):
        out = torch.empty_like(q)
        offset = 0
        for i, (n, length) in enumerate(zip(cfg["q_lens"], cfg["cache_lens"])):
            if n == 0:
                continue
            ids = table[i, :(length + page - 1) // page]
            unit = page
            if variant == "torch_tokens":
                ids = (ids[:, None] * page + torch.arange(page, device=q.device, dtype=torch.int32)).flatten()
                unit = 1
            key, value = (x.view(-1, unit * hk * dim).index_select(0, ids).view(-1, hk, dim)[:length].float()
                          for x in (k, v))
            qids = cu[i:i + 1] + torch.arange(n, device=q.device, dtype=torch.int32)
            qpos = lengths[i:i + 1] + qids - cu[i + 1:i + 2]
            kpos = torch.arange(length, device=q.device, dtype=torch.int32)
            query = q.index_select(0, qids).float()
            if cfg["rotary"]:
                cos, sin = extras
                query = _rope(query, cos.index_select(0, qpos), sin.index_select(0, qpos))
                key = _rope(key, cos[:length], sin[:length])
            hidden = kpos[None, :] >= lengths[i:i + 1]
            if cfg["causal"]:
                hidden = hidden | (kpos > qpos[:, None])
            if cfg["window"] >= 0:
                hidden = hidden | (kpos < qpos[:, None] - cfg["window"])
            x = query.transpose(0, 1).reshape(hk, -1, dim)
            scores = torch.bmm(x, key.permute(1, 2, 0)).view(heads, n, length) * dim**-0.5
            scores.masked_fill_(hidden, -torch.inf)
            if cfg["sinks"]:
                scores = torch.cat((scores, extras[0][:, None, None].expand(-1, n, 1)), dim=-1)
            prob = scores.softmax(-1).nan_to_num(0.0)[..., :length].reshape(hk, -1, length)
            y = torch.bmm(prob, value.transpose(0, 1)).view(heads, n, dim)
            out[offset:offset + n] = y.transpose(0, 1).to(q.dtype)
            offset += n
        return out

    return run

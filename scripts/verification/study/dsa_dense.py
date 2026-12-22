"""DSADenseFwdOp 的 DS-V3.2 用例。按查询块去除必然被因果掩码排除的 KV 后缀。"""
import random
from zlib import crc32

OP = "DSADenseFwdOp"
CASES = {
    f"ds-v32-kv{kv // 1024}k-{dtype}": dict(
        shape=[1, s, 128, 576], other_shape=[1, kv, 1, 576], topk=k, start=s,
        value_dim=512, dtype=dtype, backend="torch", chunks=4,
    )
    for s, kv, k in ((1024, 2048, 2048), (512, 4096, 1024))
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    _, s, heads, dim = cfg["shape"]
    _, kv, _, _ = cfg["other_shape"]
    topk, start, d = cfg["topk"], cfg["start"], cfg["value_dim"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, cache = (torch.randn(cfg[name], generator=gen, device="cpu").to(dtype)
                for name in ("shape", "other_shape"))

    # TileOPs 的 causal_topk_indices 使用清单独立随机流。两种子共用选择，只更新 Q、KV。
    rng = random.Random(1235 ^ crc32(f"{OP}:indices".encode()))
    indices = torch.full((1, s, 1, topk), kv, dtype=torch.int32)
    for t in range(s):
        n = min(start + t, kv)
        picked = rng.sample(range(n), min(topk, n))
        indices[0, t, 0, :len(picked)] = torch.tensor(picked, dtype=torch.int32)

    # 对齐 DSADecodeWorkload.ref_program，单 KV 头、stride=1、无 sink。
    mask = torch.zeros(s, kv + 1, dtype=torch.bool).scatter(1, indices[0, :, 0].long(), True)[:, :kv]
    mask = mask & (torch.arange(kv)[None, :] <= torch.arange(start, start + s)[:, None])
    key = cache[0, :, 0].float()
    output = torch.empty(1, s, heads, d, dtype=dtype)
    chunk = (256 * 1024**2) // (heads * kv * 4)
    for lo in range(0, s, chunk):
        sl = slice(lo, lo + chunk)
        score = torch.einsum("mhd,nd->hmn", q[0, sl].float(), key)
        score = (score * dim**-0.5).masked_fill(~mask[sl], -torch.inf)
        weights = score.softmax(-1).nan_to_num(0.0)
        output[0, sl] = torch.einsum("hmn,nd->mhd", weights, key[:, :d])
    return (q, cache, indices), output


def variants(case):
    return {"torch_dsa_full": "按稀疏掩码在全部 KV 上计算",
            "torch_dsa_prefix": "按查询块的因果上限裁去不可见 KV，保留块内逐行稀疏掩码"}


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, s, heads, dim = cfg["shape"]
    kv = cfg["other_shape"][1]
    start, d = cfg["start"], cfg["value_dim"]
    step = s // cfg["chunks"]

    def run(q, cache, indices):
        # 越界值和填充归入哨兵槽，同一索引出现多次仍只计入一个位置。
        idx = indices[0, :, 0]
        idx = idx.masked_fill((idx < 0) | (idx > kv), kv)
        selected = torch.zeros(s, kv + 1, dtype=torch.bool, device=q.device).scatter(1, idx.long(), True)
        pos = torch.arange(start, start + s, dtype=torch.int32, device=q.device)
        cols = torch.arange(kv, dtype=torch.int32, device=q.device)
        mask = selected[:, :kv] & (cols[None, :] <= pos[:, None])
        key = cache[0, :, 0].float()
        out = torch.empty(1, s, heads, d, device=q.device, dtype=q.dtype)
        for lo in range(0, s, step):
            sl = slice(lo, lo + step)
            end = min(kv, start + sl.stop) if variant == "torch_dsa_prefix" else kv
            query = q[0, sl].float().reshape(-1, dim)
            score = (query @ key[:end].T).view(-1, heads, end) * dim**-0.5
            prob = score.masked_fill(~mask[sl, None, :end], -torch.inf).softmax(-1).nan_to_num(0.0)
            out[0, sl] = (prob.view(-1, end) @ key[:end, :d]).view(-1, heads, d).to(q.dtype)
        return out

    return run


def check(out, expected):
    import torch

    # 本清单四项的首行都有填充，沿用原验证器的 FP16 有填充阈值。
    tol = 0.002 if expected.dtype == torch.float16 else 0.016
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

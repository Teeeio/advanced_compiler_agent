"""DSADenseFwdOp 长序列共用实现。CPU 保留全长稠密参考，设备按原选择收集 KV。"""
import random
from zlib import crc32


OP = "DSADenseFwdOp"
ALL = {
    f"mla-d{dim}-h{heads}-kv{length}k-bfloat16": dict(
        shape=[1, 4096, heads, dim], other_shape=[1, length * 1024, 1, dim],
        start=length * 1024 - 4096, topk=k, value_dim=512, dtype="bfloat16",
        backend="torch", large=True, chunks=32,
    )
    for dim, heads, k, lengths in (
        (512, 64, 512, (8, 32, 48, 64)),
        (512, 128, 1024, (8, 32, 48, 64)),
        (576, 128, 2048, (8, 32, 64, 96, 128)),
    )
    for length in lengths
}


def inputs(case, seed):
    import torch

    cfg = ALL[case]
    _, s, heads, dim = cfg["shape"]
    kv = cfg["other_shape"][1]
    start, k, d = cfg["start"], cfg["topk"], cfg["value_dim"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, cache = (torch.randn(cfg[name], generator=gen, device="cpu").bfloat16()
                for name in ("shape", "other_shape"))

    # 与清单 causal_topk_indices 相同的独立随机流。首行已可见至少 K 个键。
    rng = random.Random(1235 ^ crc32(f"{OP}:indices".encode()))
    indices = torch.empty(1, s, 1, k, dtype=torch.int32)
    for t in range(s):
        indices[0, t, 0] = torch.tensor(rng.sample(range(start + t), k), dtype=torch.int32)

    # DSADecodeWorkload.ref_program，单 KV 头、stride=1、无 sink。
    # 在完整 KV 轴执行 softmax。按原参考限制每个 FP32 分数块为 256 MiB。
    selected = torch.zeros(s, kv, dtype=torch.bool)
    selected.scatter_(1, indices[0, :, 0].long(), True)
    selected &= torch.arange(kv)[None, :] <= torch.arange(start, start + s)[:, None]
    key = cache[0, :, 0].float()
    out = torch.empty(1, s, heads, d, dtype=q.dtype)
    rows = (256 * 1024**2) // (heads * kv * 4)
    for lo in range(0, s, rows):
        sl = slice(lo, lo + rows)
        score = torch.einsum("mhd,nd->hmn", q[0, sl].float(), key)
        score.mul_(dim**-0.5).masked_fill_(~selected[sl], -torch.inf)
        prob = score.softmax(-1).nan_to_num_(0.0)
        out[0, sl] = torch.einsum("hmn,nd->mhd", prob, key[:, :d])
        del score, prob
    return (q, cache, indices), out


def variants(case):
    return {"torch_dsa_gather": "按行收集去重后的 KV，先 softmax 再乘 V",
            "torch_dsa_late_div": "按行收集去重后的 KV，减最大值取指数，乘 V 后再归一化"}


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = ALL[case]
    _, s, heads, dim = cfg["shape"]
    kv = cfg["other_shape"][1]
    start, k, d = cfg["start"], cfg["topk"], cfg["value_dim"]
    step = s // cfg["chunks"]

    def run(q, cache, indices):
        # 无效、未来和填充键归入哨兵槽。清单最大 KV 为 131072，排序时 FP32 可精确表示。
        pos = torch.arange(start, start + s, dtype=torch.int32, device=q.device)
        idx = indices[0, :, 0]
        idx = idx.masked_fill((idx < 0) | (idx > pos[:, None]), kv).float().sort(-1).values
        prev = torch.cat((torch.full_like(idx[:, :1], -1), idx[:, :-1]), -1)
        hidden = (idx == kv) | (idx == prev)
        ids = idx.masked_fill(hidden, 0).long()
        out = q.new_empty((1, s, heads, d))
        for lo in range(0, s, step):
            sl = slice(lo, lo + step)
            key = cache[0, :, 0].index_select(0, ids[sl].flatten()).view(-1, k, dim).float()
            score = torch.bmm(q[0, sl].float(), key.transpose(1, 2)).mul_(dim**-0.5)
            score.masked_fill_(hidden[sl, None, :], -torch.inf)
            if variant == "torch_dsa_gather":
                weights = score.softmax(-1).nan_to_num(0.0)
                value = torch.bmm(weights, key[:, :, :d])
            else:
                weights = (score - score.amax(-1, keepdim=True)).exp().nan_to_num(0.0)
                # 非空行至少有一个权重为 1。全空行权重全为 0，输出保留 0。
                value = torch.bmm(weights, key[:, :, :d]) / weights.sum(-1, keepdim=True).clamp_min(1)
            out[0, sl] = value.to(q.dtype)
            del key, score, weights, value
        return out

    return run


def check(out, expected):
    import torch

    if out.shape != expected.shape:
        raise AssertionError("DSA output shape mismatch")
    for actual, ref in zip(out.flatten().split(1 << 20), expected.flatten().split(1 << 20), strict=True):
        torch.testing.assert_close(actual, ref, atol=0.016, rtol=0.016, equal_nan=True)

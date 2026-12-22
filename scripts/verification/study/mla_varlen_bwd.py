"""MLAVarlenBwdOp。按请求核对完整的 192 维 dQ、dK 和 128 维 dV。"""
from itertools import accumulate

if __package__:
    from .mla_dense_bwd_long import check, variants
    from .mla_varlen import CASES as PACKED
else:
    from mla_dense_bwd_long import check, variants
    from mla_varlen import CASES as PACKED


OP = "MLAVarlenBwdOp"
# 四项均为段内 Q/K 等长的因果注意力。仅复用前向规格，反向使用独立 K 和 [H, T] LSE。
CASES = {
    name: dict(cfg, chunks=(cfg["shape"][1] // 16) * sum((n + 1023) // 1024 for n in cfg["lengths"]))
    for name, cfg in PACKED.items()
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    total, heads, dim = cfg["shape"]
    scale = dim**-0.5
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 原 MLAVarlenBwdWorkload 以存储精度直接生成 Q、K、V、dO，调用时 dO 在前。
    q, k, v, do = (torch.randn(cfg[name], generator=gen, device="cpu", dtype=dtype)
                   for name in ("shape", "shape", "other_shape", "other_shape"))
    offsets = list(accumulate(cfg["lengths"], initial=0))
    cu_q = torch.tensor(offsets, dtype=torch.int32)
    cu_kv = cu_q.clone()
    o = torch.empty_like(do)
    lse = torch.empty(heads, total, dtype=torch.float32)
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))

    # 原 _request_slabs 每次 8 头、1024 查询，完整保留该请求的所有键。
    # 同一 FP32 概率同时用于生成前向保存量和反向参考，按查询块顺序累加 dK、dV。
    for start, end in zip(offsets, offsets[1:]):
        pos = torch.arange(end - start)
        for h in range(0, heads, 8):
            hs = slice(h, h + 8)
            key, val = k[start:end, hs].float(), v[start:end, hs].float()
            grad_k, grad_v = torch.zeros_like(key), torch.zeros_like(val)
            for r in range(0, end - start, 1024):
                sl = slice(start + r, min(start + r + 1024, end))
                query, delta = q[sl, hs].float(), do[sl, hs].float()
                scores = torch.einsum("shd,nhd->hsn", query, key).mul_(scale)
                scores.masked_fill_(pos[None, :] > pos[r:r + 1024, None], -torch.inf)
                norm = scores.logsumexp(-1, keepdim=True)
                lse[hs, sl] = norm[..., 0]
                p = scores.sub_(norm).exp_()
                o[sl, hs] = torch.einsum("hsn,nhd->shd", p, val)
                dp = torch.einsum("shd,nhd->hsn", delta, val)
                ds = dp.sub_((p * dp).sum(-1, keepdim=True)).mul_(p)
                grad_v += torch.einsum("hsn,shd->nhd", p, delta)
                grad_k += torch.einsum("hsn,shd->nhd", ds, query)
                dq[sl, hs] = torch.einsum("hsn,nhd->shd", ds, key) * scale
                del scores, p, dp, ds
            dk[start:end, hs] = grad_k * scale
            dv[start:end, hs] = grad_v

    # 原 first-input-zeroed 负对照。将 dO 清零后，三个梯度均为零。
    tol = 0.001 if dtype == torch.float16 else 0.016
    if all(torch.allclose(torch.zeros_like(block), block, atol=max(0.005, tol), rtol=tol)
           for grad in (dq, dk, dv) for block in grad.flatten().split(1 << 20)):
        raise AssertionError("MLA first-input-zeroed control was accepted")
    return (do, q, k, v, o, lse, cu_q, cu_kv), (dq, dk, dv)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    total, heads, dim = cfg["shape"]
    scale = dim**-0.5

    def run(do, q, k, v, o, lse, cu_q, cu_kv):
        if lse.shape != (heads, total):
            raise ValueError("expected head-major lse")
        dq, dk, dv = (t.new_empty((heads, total, t.shape[-1])) for t in (q, k, v))
        start = 0
        for i, n in enumerate(cfg["lengths"]):
            pos = torch.arange(n, dtype=torch.int32, device=q.device)
            q_ids, k_ids = (cu[i:i + 1] + pos for cu in (cu_q, cu_kv))
            query, delta, key, val = (t.index_select(0, ids).transpose(0, 1).contiguous()
                                      for t, ids in ((q, q_ids), (do, q_ids), (k, k_ids), (v, k_ids)))
            if variant == "torch_saved_lse":
                saved = lse.index_select(1, q_ids)
            for h in range(0, heads, 16):
                hs = slice(h, h + 16)
                x, grad, keys, values = (t[hs].float() for t in (query, delta, key, val))
                grad_k, grad_v = torch.zeros_like(keys), torch.zeros_like(values)
                for r in range(0, n, 1024):
                    # 仅排除整个查询块都不可见的后缀，块内继续逐行应用因果掩码。
                    end = min(n, r + 1024)
                    rows = slice(r, end)
                    x0, g0 = x[:, rows], grad[:, rows]
                    k0, v0 = keys[:, :end], values[:, :end]
                    scores = torch.bmm(x0, k0.transpose(1, 2)).mul_(scale)
                    scores.masked_fill_(pos[None, :end] > pos[rows, None], -torch.inf)
                    if variant == "torch_softmax":
                        p = scores.softmax(-1)
                    else:
                        p = (scores - saved[hs, rows, None]).exp()
                    del scores
                    dp = torch.bmm(g0, v0.transpose(1, 2))
                    ds = dp.sub_((p * dp).sum(-1, keepdim=True)).mul_(p)
                    grad_v[:, :end] += torch.bmm(p.transpose(1, 2), g0)
                    grad_k[:, :end] += torch.bmm(ds.transpose(1, 2), x0)
                    dq[hs, start + r:start + end] = torch.bmm(ds, k0).mul_(scale).to(q.dtype)
                    del p, dp, ds
                dk[hs, start:start + n] = grad_k.mul_(scale).to(k.dtype)
                dv[hs, start:start + n] = grad_v.to(v.dtype)
            start += n
        return tuple(t.transpose(0, 1).contiguous() for t in (dq, dk, dv))

    return run

"""MLADenseBwdOp 的 4K/8K 训练用例。核对 dQ、dK、dV 和前向保存的自然对数 LSE。"""
if __package__:
    from .mla_dense_bwd import OP, variants, check as check_bf16
else:
    from mla_dense_bwd import OP, variants, check as check_bf16


CASES = {
    f"{label}-{dtype}": dict(shape=[b, s, h, 192], other_shape=[b, s, h, 128],
                             dtype=dtype, backend="torch", large=True, chunks=b * (h // 16) * (s // 1024))
    for label, b, s, h, types in (
        ("ds-v3-4k", 1, 4096, 128, ("bfloat16", "float16")),
        ("ds-v3-b2-8k", 2, 8192, 128, ("bfloat16",)),
        ("kimi-k2-8k", 1, 8192, 64, ("bfloat16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    scale = d**-0.5
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # MLADenseBwdCall 使用存储精度直接抽样，生成顺序和调用顺序不同。
    q, k, v, do = (torch.randn(cfg[name], generator=gen, device="cpu", dtype=dtype)
                   for name in ("shape", "shape", "other_shape", "other_shape"))
    o = torch.empty_like(do)
    lse = torch.empty(b, h, s, dtype=torch.float32)
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    pos = torch.arange(s)
    for i in range(b):
        for j in range(0, h, 8):
            hs = slice(j, j + 8)
            key, value = k[i, :, hs].float(), v[i, :, hs].float()
            grad_k, grad_v = torch.zeros_like(key), torch.zeros_like(value)
            # 按 TileOPs 的 1024 行顺序累加 dK、dV，前向与反向复用同一份 FP32 概率。
            for start in range(0, s, 1024):
                sl = slice(start, start + 1024)
                x, delta = q[i, sl, hs].float(), do[i, sl, hs].float()
                scores = torch.einsum("shd,nhd->hsn", x, key) * scale
                scores.masked_fill_(pos[None, :] > pos[sl, None], -torch.inf)
                norm = scores.logsumexp(-1, keepdim=True)
                lse[i, hs, sl] = norm[..., 0]
                p = (scores - norm).exp()
                o[i, sl, hs] = torch.einsum("hsn,nhd->shd", p, value)
                dp = torch.einsum("shd,nhd->hsn", delta, value)
                ds = p * (dp - (p * dp).sum(-1, keepdim=True))
                grad_v += torch.einsum("hsn,shd->nhd", p, delta)
                grad_k += torch.einsum("hsn,shd->nhd", ds, x)
                dq[i, sl, hs] = torch.einsum("hsn,nhd->shd", ds, key) * scale
                del scores, p, dp, ds
            dk[i, :, hs] = grad_k * scale
            dv[i, :, hs] = grad_v

    # 清空首个输入 dO 后，三个梯度均为零。确认原阈值会拒绝这个负例。
    rtol = 0.001 if dtype == torch.float16 else 0.016
    if all(torch.allclose(torch.zeros_like(part), part, atol=max(0.005, rtol), rtol=rtol)
           for grad in (dq, dk, dv) for part in grad.flatten().split(1 << 20)):
        raise AssertionError("MLA first-input-zeroed control was accepted")
    return (do, q, k, v, o, lse), (dq, dk, dv)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    b, s, h, d = CASES[case]["shape"]
    scale = d**-0.5

    def run(do, q, k, v, o, lse):
        dq, dk, dv = (t.new_empty((b, h, s, t.size(-1))) for t in (q, k, v))
        pos = torch.arange(s, dtype=torch.int32, device=q.device)
        for i in range(b):
            for j in range(0, h, 16):
                hs = slice(j, j + 16)
                x, key, value, delta = (t[i, :, hs].transpose(0, 1).contiguous().float()
                                        for t in (q, k, v, do))
                grad_k, grad_v = torch.zeros_like(key), torch.zeros_like(value)
                for start in range(0, s, 1024):
                    # 同一块的所有查询都无法访问 end 之后的键。块内仍按每行位置屏蔽。
                    end = min(s, start + 1024)
                    sl = slice(start, end)
                    q0, do0 = x[:, sl], delta[:, sl]
                    k0, v0 = key[:, :end], value[:, :end]
                    scores = torch.bmm(q0, k0.transpose(1, 2)).mul_(scale)
                    scores.masked_fill_(pos[None, :end] > pos[sl, None], -torch.inf)
                    if variant == "torch_softmax":
                        p = scores.softmax(-1)
                    else:
                        p = (scores - lse[i, hs, sl, None]).exp()
                    del scores
                    dp = torch.bmm(do0, v0.transpose(1, 2))
                    ds = p * (dp - (p * dp).sum(-1, keepdim=True))
                    grad_v[:, :end] += torch.bmm(p.transpose(1, 2), do0)
                    grad_k[:, :end] += torch.bmm(ds.transpose(1, 2), q0)
                    dq[i, hs, sl] = torch.bmm(ds, k0).mul_(scale).to(q.dtype)
                    del p, dp, ds
                dk[i, hs] = grad_k.mul_(scale).to(k.dtype)
                dv[i, hs] = grad_v.to(v.dtype)
        return tuple(t.transpose(1, 2).contiguous() for t in (dq, dk, dv))

    return run


def check(out, expected):
    import torch

    if expected[0].dtype == torch.bfloat16:
        return check_bf16(out, expected)
    # 原验证器的绝对误差下限为 5e-3，FP16 相对误差仍为 1e-3。
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape:
            raise AssertionError("MLADenseBwd gradient shape mismatch")
        for x, y in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(x, y, atol=0.005, rtol=0.001, equal_nan=True)

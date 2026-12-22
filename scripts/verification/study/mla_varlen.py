"""MLAVarlenFwdOp。比较按请求调用 npu_fusion_attention 的 BNSD 和 BSND 布局。"""
from itertools import accumulate

OP = "MLAVarlenFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[sum(lengths), heads, 192], other_shape=[sum(lengths), heads, 128],
                             lengths=lengths, dtype=dtype, backend="torch", large=True, chunks=len(lengths))
    for label, lengths, heads, types in (
        ("ds-v3-8x4k", [4096] * 8, 128, ("bfloat16", "float16")),
        ("ds-v3-mixed", [512, 1024, 2048, 4096, 8192, 16384], 128, ("bfloat16",)),
        ("kimi-k2-4x8k", [8192] * 4, 64, ("bfloat16",)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    total, heads, dim = cfg["shape"]
    dv = cfg["other_shape"][-1]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # MLAVarlenCall 按清单顺序生成 FP32 随机数再转存储精度。四例的 DN 均等于 DV。
    shapes = (cfg["shape"], cfg["other_shape"], (total, dim - dv), cfg["other_shape"])
    q, k_nope, k_pe, v = (torch.randn(shape, generator=gen, device="cpu").to(dtype) for shape in shapes)
    offsets = list(accumulate(cfg["lengths"], initial=0))
    cu = torch.tensor(offsets, dtype=torch.int32)

    # 保留原参考每组 8 个头、1024 行的 FP32 分块和整段键轴。
    out = torch.empty_like(v)
    lse = torch.empty(total, heads, dtype=torch.float32)
    for start, end in zip(offsets, offsets[1:]):
        key = torch.cat((k_nope[start:end], k_pe[start:end, None].expand(-1, heads, -1)), -1).float()
        value = v[start:end].float()
        rows = torch.arange(end - start)
        for h in range(0, heads, 8):
            hs = slice(h, h + 8)
            for r in range(0, end - start, 1024):
                sl = slice(start + r, min(start + r + 1024, end))
                score = torch.einsum("shd,nhd->hsn", q[sl, hs].float(), key[:, hs])
                score.mul_(dim**-0.5).masked_fill_(rows[None, :] > rows[r:r + 1024, None], -torch.inf)
                out[sl, hs] = torch.einsum("hsn,nhd->shd", score.softmax(-1), value[:, hs]).to(dtype)
                lse[sl, hs] = score.logsumexp(-1).T
    return (q, k_nope, k_pe, v, cu), (out, lse)


def variants(case):
    return {"torch_fa_bnsd": "逐请求拼接共享位置键，转头优先布局执行因果融合注意力",
            "torch_fa_bsnd": "保留序列优先布局，避免 Q、K、V 转置及连续化"}


def build(case, variant):
    import torch
    import torch_npu

    layout = {"torch_fa_bnsd": "BNSD", "torch_fa_bsnd": "BSND"}[variant]
    cfg = CASES[case]
    total, heads, dim = cfg["shape"]
    dv = cfg["other_shape"][-1]

    def run(q, k_nope, k_pe, v, cu):
        # sparse_mode=2 使用压缩因果掩码，True 表示不可见。
        axis = torch.arange(2048, device=q.device, dtype=torch.int32)
        mask = axis[None, :] > axis[:, None]
        out = torch.empty_like(v)
        lse = torch.empty(total, heads, dtype=torch.float32, device=q.device)
        start = 0
        for i, length in enumerate(cfg["lengths"]):
            ids = cu[i:i + 1] + torch.arange(length, dtype=torch.int32, device=q.device)
            query, content, pe, value = (x.index_select(0, ids) for x in (q, k_nope, k_pe, v))
            key = torch.cat((content, pe[:, None].expand(-1, heads, -1)), -1)
            # 融合接口要求 K 和 V 等宽。补零只影响额外的值通道，返回前裁除。
            value = torch.nn.functional.pad(value, (0, dim - dv))
            if layout == "BNSD":
                query, key, value = (x.transpose(0, 1).contiguous() for x in (query, key, value))
            attn, peak, mass = torch_npu.npu_fusion_attention(
                query[None], key[None], value[None], heads, layout, scale=dim**-0.5,
                atten_mask=mask, sparse_mode=2, keep_prob=1.0, inner_precise=0,
            )[:3]
            sl = slice(start, start + length)
            result = attn[0].transpose(0, 1) if layout == "BNSD" else attn[0]
            out[sl] = result[..., :dv]
            # 两种布局的 FP32 softmax 统计均为 [B, H, S, 8]，最后一维重复。
            lse[sl] = (peak[0, :, :, 0] + mass[0, :, :, 0].log()).T
            start += length
        return out, lse

    return run


def check(out, expected):
    import torch

    tol = 0.02 if expected[0].dtype == torch.bfloat16 else 0.004
    for actual, ref, bound in zip(out, expected, (tol, 0.002), strict=True):
        if actual.shape != ref.shape:
            raise AssertionError("MLA packed output shape mismatch")
        for x, y in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(x, y, atol=bound, rtol=bound, equal_nan=True)

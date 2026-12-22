"""MergeAttentionStatesFwdOp。仅覆盖 Ascend attention.yaml 的 5 个规格用例。"""
from zlib import crc32

OP = "MergeAttentionStatesFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[tokens, heads, 128], dtype=dtype, backend="torch")
    for label, tokens, heads, dtypes in (
        ("ds-v3-chunked-prefill", 8192, 128, ("bfloat16", "float16")),
        ("llama-70b-cascade", 4096, 64, ("bfloat16",)),
        ("qwen3-235b-dcp", 256, 64, ("bfloat16",)),
        ("qwen3-235b-dcp-ragged", 1007, 64, ("float16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    # MergeAttentionStatesCall 使用四个独立随机流。以双种子协议替换固定的 WORKLOAD_SEED。
    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])
    args = []
    for tag in ("v_a", "s_a", "v_b", "s_b"):
        rng = torch.Generator(device="cpu").manual_seed(seed ^ crc32(f"MergeAttentionStatesCall:{tag}".encode()))
        if tag.startswith("v"):
            args.append(torch.randn(cfg["shape"], dtype=dtype, generator=rng, device="cpu"))
        else:
            args.append(torch.randn(cfg["shape"][:2], dtype=torch.float32, generator=rng, device="cpu") * 4 + 5)

    # 按原参考的自然对数公式在 CPU 做分段对照。NPU 两版均整张计算。
    v, s = torch.empty_like(args[0]), torch.empty_like(args[1])
    for start in range(0, v.shape[0], 512):
        part = slice(start, start + 512)
        va, sa, vb, sb = (x[part] for x in args)
        peak = torch.maximum(sa, sb)
        peak = torch.where(peak == -torch.inf, 0, peak)
        a, b = (sa - peak).exp(), (sb - peak).exp()
        total = a + b
        va = torch.where((sa == -torch.inf)[..., None], 0, va.float())
        vb = torch.where((sb == -torch.inf)[..., None], 0, vb.float())
        v[part] = va * (a / total.clamp_min(1))[..., None] + vb * (b / total.clamp_min(1))[..., None]
        s[part] = total.log() + peak
    return tuple(args), (v, s)


def variants(case):
    return {
        "torch_mask_fp32": "先转换到 FP32，再屏蔽无效状态",
        "torch_mask_input": "按输入精度屏蔽无效状态，减少掩码读写，仍在 FP32 合并",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(va, sa, vb, sb):
        peak = torch.maximum(sa, sb)
        peak = peak.masked_fill(peak == -torch.inf, 0.0)
        a, b = (sa - peak).exp(), (sb - peak).exp()
        total = a + b
        denom = total.clamp_min(1.0)
        dtype = va.dtype
        if variant == "torch_mask_fp32":
            va, vb = va.float(), vb.float()
        va = va.masked_fill((sa == -torch.inf).unsqueeze(-1), 0.0).float()
        vb = vb.masked_fill((sb == -torch.inf).unsqueeze(-1), 0.0).float()
        v = va * (a / denom).unsqueeze(-1) + vb * (b / denom).unsqueeze(-1)
        return v.to(dtype), total.log() + peak

    return run


def check(out, expected):
    import torch

    v, s = out
    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected[0].dtype]
    for i in range(0, len(v), 512):
        torch.testing.assert_close(v[i:i + 512], expected[0][i:i + 512], rtol=tol, atol=tol, equal_nan=True)
    torch.testing.assert_close(s, expected[1], rtol=1e-5, atol=1e-5)

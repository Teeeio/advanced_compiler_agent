"""Ledger FP8QuantPerTokenGroupFwdOp uses the delivered FP8QuantFwdOp contract.

The 950 manifest names match perf/perf.json exactly. It has a 4D input, a
1e-4 floor and (scale, codes), unlike the flat 1e-10 GPU manifest calls.
"""
if __package__:
    from .fp8_bytes import encode
else:
    from fp8_bytes import encode

OP = "FP8QuantPerTokenGroupFwdOp"
MANIFEST_OP = "FP8QuantFwdOp"
CASES = {
    f"kv-index-{label}-{kind}": dict(shape=[1, t, 1, d], dtype=kind, backend="torch")
    for label, t, d, kinds in (
        ("8k", 8192, 64, ("float16", "bfloat16")),
        ("4k", 4096, 128, ("float32",)),
        ("context-chunk", 3072, 128, ("float16", "bfloat16")),
    )
    for kind in kinds
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    x = torch.randn(cfg["shape"], dtype=getattr(torch, cfg["dtype"]),
                    generator=torch.Generator().manual_seed(seed))
    values = x.float()
    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.
    codes = (values / scale).clamp(-448., 448.).to(torch.float8_e4m3fn)
    return (x,), (scale.squeeze(-1), codes)


def variants(case):
    return {
        "torch_div": "沿最后一维归约并逐元素除以 FP32 scale，按 E4M3FN 就近偶数舍入",
        "torch_reciprocal": "按行计算 448 / amax，逐元素乘法量化，保留原 FP32 scale",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)

    def run(x):
        values = x.float()
        peak = values.abs().amax(-1, keepdim=True).clamp_min(1e-4)
        scale = peak / 448.
        normalized = values / scale if variant == "torch_div" else values * (448. / peak)
        return scale.squeeze(-1), encode(normalized.clamp(-448., 448.))

    return run


def check(out, expected):
    import torch

    scale, codes = out
    target, ref = expected
    torch.testing.assert_close(scale, target, rtol=1e-6, atol=0.)
    if codes.shape != ref.shape or codes.dtype != ref.dtype:
        raise AssertionError("FP8 code layout mismatch")
    delta = (codes.view(torch.uint8).int() - ref.view(torch.uint8).int()).abs()
    if delta.max() > 1 or not torch.isfinite(codes.float()).all() or not torch.isfinite(ref.float()).all():
        raise AssertionError("nonfinite FP8 value or more than one code apart")

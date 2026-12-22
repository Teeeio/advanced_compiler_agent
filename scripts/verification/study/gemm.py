"""20 GemmFwdOp cases, CPU oracle and tolerances from workloads/gemm.py."""
OP = "GemmFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[m, k], other_shape=[n, k] if trans else [k, n],
                              trans_b=trans, dtype=dtype, backend="torch")
    for label, m, n, k in (
        ("square-1k", 1024, 1024, 1024),
        ("ds-v3-decode-qkv-a", 128, 2112, 7168),
        ("ds-v3-decode-down", 128, 7168, 2048),
        ("ds-v3-prefill-qkv-a", 4096, 2112, 7168),
        ("ds-v3-prefill-down", 4096, 7168, 2048),
        ("ds-v3-prefill-mlp-up", 4096, 4096, 7168),
        ("ds-v3-prefill-o-proj", 4096, 7168, 16384),
        ("ds-v3-prefill-q-b", 4096, 24576, 1536),
        ("ds-v3-m16-mlp-up", 16, 4096, 7168),
        ("ds-v3-m32-mlp-up", 32, 4096, 7168),
        ("ds-v3-m64-down", 64, 7168, 2048),
        ("ds-v3-m96-qkv-a", 96, 2112, 7168),
        ("ds-v3-m1-qkv-a", 1, 2112, 7168),
        ("ds-v3-m2-qkv-a", 2, 2112, 7168),
        ("qwen3-8b-gate-up-decode", 1, 24576, 4096),
        ("qwen3-8b-gate-up-b32", 32, 24576, 4096),
        ("qwen3-8b-down-prefill", 128, 4096, 12288),
        ("vit-l16-in21k-head", 256, 21843, 1024),
    )
    for trans in [label != "square-1k"]
    for dtype in (("float16", "bfloat16") if label in ("square-1k", "ds-v3-prefill-mlp-up") else ("bfloat16",))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    a, b = (torch.randn(cfg[key], generator=rng, device="cpu", dtype=getattr(torch, cfg["dtype"]))
            for key in ("shape", "other_shape"))
    return (a, b), a @ (b.T if cfg["trans_b"] else b)


def variants(case):
    return {"mm_kn": "按 K×N 连续布局计算，显式转置复制计入调用",
            "linear_nk": "用 N×K 连续权重执行无偏置线性层，显式转置复制计入调用"}


def build(case, variant):
    import torch

    trans = CASES[case]["trans_b"]
    if variant == "mm_kn":
        return lambda a, b: torch.mm(a, b.T.contiguous() if trans else b)
    if variant == "linear_nk":
        return lambda a, b: torch.nn.functional.linear(a, b if trans else b.T.contiguous())
    raise ValueError(variant)


def check(out, expected):
    import torch

    tol = 1e-3 if expected.dtype == torch.float16 else 1.6e-2
    # The two M=1 cases have unique N values. Match GemmWorkload.verification's GEMV scaling.
    atol = tol
    if expected.shape[0] == 1:
        k = {2112: 7168, 24576: 4096}[expected.shape[1]]
        atol *= max(1.0, k / 2048)
    for block, ref in zip(out.split(128), expected.split(128), strict=True):
        torch.testing.assert_close(block, ref, rtol=tol, atol=atol)

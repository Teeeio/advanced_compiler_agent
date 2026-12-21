"""910B2C 框架对照。用例来自 TileOPs-ascend950 的 reduction.yaml。"""

OP = "AmaxFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=shape, dim=dim, dtype=dtype, backend="torch")
    for label, shape, dim, dtypes in (
        ("hidden-state", [2048, 4096], -1, ("float16", "bfloat16")),
        ("long-seq", [64, 32768], -1, ("bfloat16",)),
        ("3d-multidim", [4, 128, 4096], [0, 2], ("float16",)),
        ("mlp-intermediate", [2048, 11008], -1, ("float32",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["shape"], device="cpu", dtype=torch.float32, generator=gen)
    x = x.to(getattr(torch, cfg["dtype"]))
    return (x,), torch.amax(x.float(), dim=cfg["dim"]).to(x.dtype)


def variants(case):
    options = {"torch_amax": "框架基线，torch.amax 一次归约全部指定轴"}
    if CASES[case]["dim"] == -1:
        options["torch_max_values"] = "框架对照，torch.max 同时计算索引，仅取最大值"
    else:
        options["torch_amax_staged"] = "框架对照，torch.amax 先归约轴 2，再归约轴 0"
    return options


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(f"{case}: unknown Amax variant {variant}")
    dim = CASES[case]["dim"]
    if variant == "torch_amax":
        return lambda x: torch.amax(x, dim=dim)
    if variant == "torch_max_values":
        return lambda x: torch.max(x, dim=dim).values
    return lambda x: torch.amax(torch.amax(x, dim=2), dim=0)


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, rtol=0, atol=0)

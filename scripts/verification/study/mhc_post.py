"""Ascend MHCPostFwdOp 的三输入框架对照。沿用交付版的 4 路展开和扁平残差。"""

OP = "MHCPostFwdOp"
CASES = {
    f"hidden-{width}": dict(shape=[batch, width], dtype="bfloat16", streams=4, backend="torch")
    for batch, width in ((1, 1280), (2, 1920), (4, 2560))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, width = cfg["shape"]
    n = cfg["streams"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # workloads.sequence_modeling.mhc.MHCPostWorkload
    x = torch.randn(b, width, device="cpu", dtype=torch.bfloat16, generator=rng)
    h = torch.randn(b, n, device="cpu", dtype=torch.float32, generator=rng)
    residual = torch.randn(b, n * width, device="cpu", dtype=torch.bfloat16, generator=rng)
    product = (h.unsqueeze(2) @ x.unsqueeze(1).float()).reshape(b, n * width)
    return (x, h, residual), (product + residual.float()).bfloat16()


def variants(case):
    return {
        "torch_outer_bmm": "FP32 批量矩阵乘法计算外积，加入残差后转回 BF16",
        "torch_outer_mul": "FP32 广播乘法计算外积，加入残差后转回 BF16",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(x, h, residual):
        column = h.unsqueeze(-1)
        row = x.float().unsqueeze(1)
        if variant == "torch_outer_bmm":
            product = torch.bmm(column, row)
        else:
            product = column * row
        return (product.flatten(1) + residual.float()).bfloat16()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

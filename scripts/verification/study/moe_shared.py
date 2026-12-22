"""SharedExpertMLPFwdOp 框架对照。完整门控、上投影和下投影，末次统一转换输出。"""

OP = "SharedExpertMLPFwdOp"
CASES = {
    f"{t}x{h}x{s}-{dtype}": dict(shape=[t, h, s], dtype=dtype, backend="torch", large=(s == 18432))
    for t, h, s, dtypes in (
        (1, 7168, 18432, ("bfloat16",)),
        (512, 7168, 18432, ("bfloat16",)),
        (32, 7168, 2048, ("bfloat16", "float16")),
        (4096, 7168, 2048, ("bfloat16",)),
        (32, 5120, 1536, ("bfloat16",)),
    )
    for dtype in dtypes
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, h, s = cfg["shape"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x, gate_up, down = (torch.randn(dims, device="cpu", generator=gen).to(dtype).mul_(scale)
                        for dims, scale in (((t, h), .1), ((2 * s, h), .02), ((h, s), .02)))
    gate, up = (x.float() @ gate_up.float().T).chunk(2, dim=-1)
    activation = torch.nn.functional.silu(gate) * up
    return (x, gate_up, down), (activation @ down.float().T).to(dtype)


def variants(case):
    return {
        "torch_linear_stacked": "按原堆叠矩阵计算门控与上投影，再做 SiLU 乘法和下投影",
        "torch_linear_split": "分别计算门控与上投影，分开转换 FP32 权重再合并激活",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    chunks = 4 if CASES[case]["large"] else 1

    def run(x, gate_up, down):
        hidden = x.float()
        gates, ups = gate_up.chunk(2)
        # Kimi 的 18432 维按中间轴分四块，转换、拼接均计时。下投影只舍入一次。
        activations = []
        for g, u in zip(gates.chunk(chunks), ups.chunk(chunks)):
            if variant == "torch_linear_stacked":
                weights = gate_up if chunks == 1 else torch.cat((g, u))
                gate, up = torch.nn.functional.linear(hidden, weights.float()).chunk(2, dim=-1)
            else:
                gate = torch.nn.functional.linear(hidden, g.float())
                up = torch.nn.functional.linear(hidden, u.float())
            activations.append(torch.nn.functional.silu(gate) * up)
        act = torch.cat(activations, -1) if chunks > 1 else activations[0]
        return torch.nn.functional.linear(act, down.float()).to(x.dtype)

    return run


def check(out, expected):
    import torch

    # workloads.moe.moe_verification 与 workloads.numerics.assert_normalized_error。
    if out.shape != expected.shape:
        raise AssertionError("shared expert output shape")
    error = energy = 0.
    for actual, ref in zip(out.flatten().split(1 << 20), expected.flatten().split(1 << 20)):
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
        a, b = actual.double(), ref.double()
        error += ((a - b) ** 2).sum().item()
        energy += (a * a + b * b).sum().item()
    if not error <= 1e-4 * energy:
        raise AssertionError("normalized squared error exceeds 1e-4")

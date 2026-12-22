"""SSDStatePassingFwdOp 框架对照。每块输出进入该块的状态，另返回末态。"""

OP = "SSDStatePassingFwdOp"
CASES = {
    name: dict(shape=[b, c, h, n], dtype=dtype, initial=initial, backend="torch")
    for name, b, c, h, n, dtype, initial in (
        ("flat-fp32", 1, 16, 64, 8192, "float32", True),
        ("2p7b-fp16", 2, 128, 80, 128, "float16", False),
        ("1p3b-fp16", 1, 16, 64, 128, "float16", False),
        ("1p3b-bf16", 1, 16, 64, 128, "bfloat16", False),
        ("1p3b-init-fp16", 1, 16, 64, 128, "float16", True),
        ("1p3b-init-bf16", 1, 16, 64, 128, "bfloat16", True),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, c, h, n = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    states = torch.randn(b, c, h, n, device="cpu", generator=rng).to(getattr(torch, cfg["dtype"])) * 0.1
    # 与 SSDStatePassingFwdCall 一致，先生成原始输入，再用负累积和替换衰减。
    torch.randn(b, h, c, device="cpu", generator=rng)
    initial = torch.randn(b, h, n, device="cpu", generator=rng) * 0.1 if cfg["initial"] else None
    decay = -torch.rand(b, h, c, device="cpu", generator=rng).cumsum(-1)
    args = (states, decay) if initial is None else (states, decay, initial)
    state = decay.new_zeros((b, h, n)) if initial is None else initial
    previous = []
    for i in range(c):
        previous.append(state)
        state = decay[:, :, i].exp().unsqueeze(-1) * state + states[:, i].float()
    return args, (torch.stack(previous, 1), state)


def variants(case):
    return {
        "torch_step_exp": "逐块计算 FP32 衰减并更新状态",
        "torch_precompute_exp": "预先计算全部衰减，按块递推 FP32 状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    b, c, h, n = CASES[case]["shape"]

    def run(states, decay, initial=None):
        state = decay.new_zeros((b, h, n)) if initial is None else initial
        scales = decay.exp() if variant == "torch_precompute_exp" else None
        previous = []
        for i in range(c):
            previous.append(state)
            scale = decay[:, :, i].exp() if scales is None else scales[:, :, i]
            state = state * scale.unsqueeze(-1) + states[:, i].float()
        return torch.stack(previous, 1), state

    return run


def check(out, expected):
    import torch

    # 两个输出都是 FP32，统一沿用原参考中最严的 FP16 输入阈值。
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

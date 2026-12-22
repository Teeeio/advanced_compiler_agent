"""DeltaNetRecurrentFwdOp 单步框架对照。计算输出和新状态，重复采样始终读取同一初态。"""

OP = "DeltaNetRecurrentFwdOp"
CASES = {
    f"serving-b{b}-h{h}-bfloat16": dict(shape=[b, h, 128, 128], dtype="bfloat16", backend="torch")
    for b, heads in ((1, (8, 16, 32, 48, 64)), (8, (32, 48, 64)))
    for h in heads
}


def inputs(case, seed):
    import torch

    b, h, dk, dv = CASES[case]["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # 先按清单物化 beta，再按 DeltaNetDecodeCall 的私有步骤替换为 [0, 0.5)。
    q, k, v, raw, state = (torch.randn(shape, generator=rng, device="cpu").bfloat16()
                           for shape in ((b, h, dk), (b, h, dk), (b, h, dv), (b, h), (b, h, dk, dv)))
    beta = torch.rand(raw.shape, generator=rng, device="cpu").bfloat16() * .5
    args = (q * .1, k * .1, v * .1, beta, state * .1)
    q, k, v, beta, state = (x.float() for x in args)
    old = torch.einsum("bhkv,bhk->bhv", state, k)
    update = beta.unsqueeze(-1) * (v - old)
    retained = torch.einsum("bhkv,bhk->bhv", state, q)
    delta = torch.einsum("bhk,bhk->bh", q, k).unsqueeze(-1) * update
    new = state + k.unsqueeze(-1) * update.unsqueeze(-2)
    return args, ((retained + delta).bfloat16(), new.bfloat16())


def variants(case):
    return {
        "torch_delta_sum": "先沿键轴求和，再用更新后的状态计算查询输出",
        "torch_delta_bmm": "合并批次和头，分别用 FP32 批量矩阵乘法读取旧值和更新后的输出",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    b, h, dk, dv = CASES[case]["shape"]

    def project(key, state):
        if variant == "torch_delta_sum":
            return (key.unsqueeze(-1) * state).sum(-2)
        return torch.bmm(key.reshape(b * h, 1, dk), state.reshape(b * h, dk, dv)).reshape(b, h, dv)

    def run(q, k, v, beta, state):
        state = state.float()
        k = k.float()
        correction = (v.float() - project(k, state)) * beta.float().unsqueeze(-1)
        new = state + k.unsqueeze(-1) * correction.unsqueeze(-2)
        return project(q.float(), new).bfloat16(), new.bfloat16()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=.002, rtol=.002)

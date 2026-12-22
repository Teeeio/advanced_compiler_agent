"""GLARecurrentFwdOp 单步框架对照。逐键衰减并写入 KV 外积，再投影到查询。"""

OP = "GLARecurrentFwdOp"
CASES = {
    f"serving-b{b}-h{h}": dict(shape=[b, h, 128, 128], scale=128**-.5, dtype="bfloat16", backend="torch")
    for b, heads in ((1, (8, 16, 32, 48, 64)), (8, (32, 48, 64)))
    for h in heads
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, h, dk, dv = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # 清单会先生成门控张量，GLADecodeCall 再用同一随机流抽取负的对数门值。
    q, k, v, raw, state = (torch.randn(shape, generator=rng, device="cpu").bfloat16()
                           for shape in ((b, h, dk), (b, h, dk), (b, h, dv), (b, h, dk), (b, h, dk, dv)))
    gate = -torch.rand(raw.shape, generator=rng, device="cpu").bfloat16()
    args = (q * .1, k * .1, v * .1, gate, state * .1)
    q, k, v, gate, state = (x.float() for x in args)
    new = gate.exp().unsqueeze(-1) * state + k.unsqueeze(-1) * v.unsqueeze(-2)
    out = cfg["scale"] * torch.einsum("bhk,bhkv->bhv", q, new)
    return args, (out.bfloat16(), new.bfloat16())


def variants(case):
    return {
        "torch_gla_sum": "FP32 逐键更新后按键轴求和投影",
        "torch_gla_bmm": "合并批次和头，用 FP32 批量矩阵乘法投影已更新状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, h, dk, dv = cfg["shape"]

    def run(q, k, v, gate, state):
        new = state.float() * gate.float().exp().unsqueeze(-1) + k.float().unsqueeze(-1) * v.float().unsqueeze(-2)
        if variant == "torch_gla_sum":
            proj = (new * q.float().unsqueeze(-1)).sum(-2)
        else:
            proj = torch.bmm(q.float().reshape(b * h, 1, dk), new.reshape(b * h, dk, dv)).reshape(b, h, dv)
        return (proj * cfg["scale"]).bfloat16(), new.bfloat16()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=.003, rtol=.003)

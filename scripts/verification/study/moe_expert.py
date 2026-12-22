"""MoEExpertMLPFwdOp，GPT-OSS-20B 的均匀紧凑专家布局。"""

OP = "MoEExpertMLPFwdOp"
CASES = {
    "gpt-oss-20b-prefill-bf16": dict(shape=[32, 5760, 2880], other_shape=[4096, 2880],
                                    dtype="bfloat16", backend="torch", large=True, chunks=1),
}


def activate(y):
    import torch

    gate = y[..., ::2].clamp_max(7.)
    up = y[..., 1::2].clamp(-7., 7.)
    return (up + 1.) * gate * torch.sigmoid(1.702 * gate)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, n, h = cfg["shape"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x, gu, down, bg, bd = (torch.randn(dims, generator=gen, device="cpu").bfloat16() for dims in
                            (cfg["other_shape"], cfg["shape"], (e, h, n//2), (e, n), (e, h)))
    for v in (x, gu, down):
        v.mul_(.02)
    gu.mul_(4. / (x[:64].float() @ gu[0].float().T).std().item())
    ends = torch.arange(1, e+1, dtype=torch.int32, device="cpu") * (len(x)//e)
    out = torch.empty_like(x)
    for i, rows in enumerate(x.chunk(e)):
        gate_up = rows.float() @ gu[i].float().T + bg[i].float()
        # 原参考通过两次独立的 grouped GEMM 计算，第一段结果按输入精度舍入。
        act = activate(gate_up).bfloat16()
        out.view(e, -1, h)[i] = act.float() @ down[i].float().T + bd[i].float()
    return (x, gu, down, ends, bg, bd), out


def variants(case):
    return {
        "torch_bmm_view": "门控与下投影的 FP32 权重使用转置视图",
        "torch_bmm_contiguous": "门控与下投影的权重转置后连续化，再转 FP32",
    }


def project(x, gu, down, bg, bd, variant, *, round_activation):
    import torch

    def weight(w):
        if variant == "torch_bmm_view":
            return w.float().transpose(1, 2)
        return w.transpose(1, 2).contiguous().float()

    y = torch.bmm(x.float(), weight(gu)) + bg.float()[:, None]
    gate, up = y[..., ::2].clamp_max(7.), y[..., 1::2].clamp(-7., 7.)
    act = (up + 1.) * gate * torch.sigmoid(gate * 1.702)
    if round_activation:
        act = act.bfloat16().float()
    return torch.bmm(act, weight(down)) + bd.float()[:, None]


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    e, _, h = CASES[case]["shape"]

    def run(x, gu, down, ends, bg, bd):
        # 此项清单下每个专家有相同的容量，所有行都已物化且有效。
        m = len(x)//e
        pos = ends[:, None] - m + torch.arange(m, device=x.device, dtype=torch.int32)
        rows = x.index_select(0, pos.flatten().long()).reshape(e, m, h)
        return project(rows, gu, down, bg, bd, variant, round_activation=True).reshape_as(x).bfloat16()

    return run


def check(out, expected):
    import torch

    if out.dtype != expected.dtype:
        raise AssertionError("expert MLP output dtype")
    torch.testing.assert_close(out.float(), expected.float(), atol=.1, rtol=.02)

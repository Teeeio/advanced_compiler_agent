"""MoEExpertMLPFwdOp 的 128 专家规格。每次处理 32 个专家，保留全部权重。"""

if __package__:
    from . import moe_expert
else:
    import moe_expert

OP, variants, check = moe_expert.OP, moe_expert.variants, moe_expert.check
CASES = {
    f"qwen3-235b-{label}-{suffix}": dict(shape=[128, 3072, 4096], other_shape=[p, 4096],
                                         dtype=dtype, backend="torch", large=True, chunks=4, bias=False)
    for label, p in (("decode", 4096), ("prefill", 32768))
    for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"))
}
for label, rows in (("decode", 256), ("prefill", 16384)):
    CASES[f"gpt-oss-120b-{label}-bf16"] = dict(shape=[128, 5760, 2880], other_shape=[rows, 2880],
                                               dtype="bfloat16", backend="torch", large=True, chunks=4, bias=True)


def weights(cfg, gen):
    import torch

    e, n, h = cfg["shape"]
    return tuple(torch.randn(shape, generator=gen, device="cpu").to(getattr(torch, cfg["dtype"])).mul_(.02)
                 for shape in ((e, n, h), (e, h, n // 2)))


def biases(cfg, gen, x, gu, down, *, routed):
    import torch

    if not cfg["bias"]:
        return ()
    # 三个工作负载都以首 64 行与专家 0 标定 swigluoai。仅融合路由另标定偏置和下投影。
    e, n, h = cfg["shape"]
    bg, bd = (torch.randn(e, width, generator=gen, device="cpu").to(x.dtype) for width in (n, h))
    rows = x[:64].float()
    gu.mul_(4. / (rows @ gu[0].float().T).std().item())
    if routed:
        sample = rows @ gu[0].float().T
        bg.mul_(.5 * sample.std().item())
        act = moe_expert.activate(sample + bg[0].float())
        down.mul_(.1 / (act @ down[0].float().T).std().item())
        bd.mul_(.5 * (act @ down[0].float().T).std().item())
    return bg, bd


def reference(rows, gu, down, bias, i, *, rounded):
    import torch

    y = rows.float() @ gu[i].float().T
    if bias:
        act = moe_expert.activate(y + bias[0][i].float())
    else:
        gate, up = y.chunk(2, -1)
        act = torch.nn.functional.silu(gate) * up
    # 分组 MLP 的第一段 GEMM 返回存储精度，融合专家则全程用 FP32。
    if rounded:
        act = act.to(rows.dtype).float()
    z = act @ down[i].float().T
    return z + bias[1][i].float() if bias else z


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["other_shape"], generator=gen, device="cpu").to(getattr(torch, cfg["dtype"])).mul_(.02)
    gu, down = weights(cfg, gen)
    bias = biases(cfg, gen, x, gu, down, routed=False)
    # 原 tight physical_psum 平均分配，六项 P 均为 E 的整数倍。
    e = len(gu)
    ends = torch.arange(1, e + 1, dtype=torch.int32) * (len(x) // e)
    out = torch.empty_like(x)
    for i, rows in enumerate(x.chunk(e)):
        out.view(e, -1, x.shape[1])[i] = reference(rows, gu, down, bias, i, rounded=True)
    return (x, gu, down, ends, *bias), out


def project(rows, gu, down, bias, variant, *, rounded):
    import torch

    if bias:
        return moe_expert.project(rows, gu, down, *bias, variant, round_activation=rounded)

    def weight(w):
        if variant == "torch_bmm_view":
            return w.float().transpose(1, 2)
        return w.transpose(1, 2).contiguous().float()

    gate, up = torch.bmm(rows.float(), weight(gu)).chunk(2, -1)
    act = torch.nn.functional.silu(gate) * up
    if rounded:
        act = act.to(rows.dtype).float()
    return torch.bmm(act, weight(down))


def build(case, variant):
    import torch

    cfg = CASES[case]
    e, _, h = cfg["shape"]
    m = cfg["other_shape"][0] // e

    def run(x, gu, down, ends, *bias):
        positions = ends[:, None] - m + torch.arange(m, device=x.device, dtype=torch.int32)
        rows = x.index_select(0, positions.flatten().long()).view(e, m, h)
        out = torch.empty_like(rows)
        for i in range(0, e, e // cfg["chunks"]):
            sl = slice(i, i + e // cfg["chunks"])
            out[sl] = project(rows[sl], gu[sl], down[sl], tuple(b[sl] for b in bias), variant, rounded=True)
        return out.view_as(x)

    return run

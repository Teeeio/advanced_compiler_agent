"""MoEGroupedGemmFwdOp 非 FP8 框架对照。只取最重单个权重张量不超过 4 GiB 的台账用例。

shape 为最大输入 B 的物理形状，other_shape 为 A。所有候选都计入路由、转置、
类型转换、偏置、激活和还原布局的开销。均匀分配的紧凑布局按清单最大行数特化。
"""

OP = "MoEGroupedGemmFwdOp"
CASES = {
    label + "-bfloat16": dict(shape=[e, 2 * n if gated else n, k],
        other_shape=[e, p // e, k] if masked else [p, k], masked=masked, bias=bias,
        activation="swigluoai" if gated else None, dtype="bfloat16", backend="torch",
        large=e >= 32, chunks=4 if e >= 32 else 1)
    for label, p, e, k, n, masked, bias, gated in (
        ("ds-v3-ep8-masked", 4096, 32, 7168, 4096, True, False, False),
        ("qwen3-30b-ep8-decode", 8, 16, 2048, 1536, False, False, False),
        ("qwen3-30b-ep8-routed256", 256, 16, 2048, 1536, False, False, False),
        ("gpt-oss-120b-t64-up", 256, 128, 2880, 2880, False, True, True),
        ("gpt-oss-120b-t64-down", 256, 128, 2880, 2880, False, True, False),
        ("gpt-oss-120b-t4096-up", 16384, 128, 2880, 2880, False, True, True),
        ("gpt-oss-120b-t4096-down", 16384, 128, 2880, 2880, False, True, False),
        ("gpt-oss-20b-t1024-up", 4096, 32, 2880, 2880, False, True, True),
        ("gpt-oss-20b-t1024-down", 4096, 32, 2880, 2880, False, True, False),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    experts, width, k = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    a, b = (torch.randn(shape, device="cpu", generator=rng).bfloat16().mul_(.02)
            for shape in (cfg["other_shape"], cfg["shape"]))
    # manifest.primitives.moe_layout_metadata：掩码布局为交替有效行数，紧凑布局为排他结束位置。
    if cfg["masked"]:
        m = a.shape[1]
        sizes = [m if i % 2 == 0 else m // 2 for i in range(experts)]
        meta = torch.tensor(sizes, dtype=torch.int32, device="cpu")
    else:
        m, remainder = divmod(len(a), experts)
        sizes = [m + (i < remainder) for i in range(experts)]
        meta = torch.tensor(sizes, device="cpu").cumsum(0, dtype=torch.int32)
    args = (a, b, meta)
    if cfg["bias"]:
        bias = torch.randn(experts, width, device="cpu", generator=rng).bfloat16()
        args += (bias,)
        # 原参考只在带偏置的这两类用例上重新标定权重。
        std = (a.reshape(-1, k)[:64].float() @ b[0].float().T).std().item()
        b.mul_((4. if cfg["activation"] else 1.) / std)

    out = torch.zeros(*a.shape[:-1], width, dtype=torch.float32, device="cpu")
    start = 0
    for i, count in enumerate(sizes):
        rows = (i, slice(0, count)) if cfg["masked"] else slice(start, start + count)
        if count:
            product = a[rows].float() @ b[i].float().T
            out[rows] = product + bias[i].float() if cfg["bias"] else product
        start += count
    if cfg["activation"]:
        gate = out[..., ::2].clamp(max=7.)
        up = out[..., 1::2].clamp(-7., 7.)
        out = (up + 1.) * gate * torch.sigmoid(1.702 * gate)
    return args, out.bfloat16()


def variants(case):
    return {
        "torch_bmm_view": "按专家分批，FP32 权重转置视图直接进行批量矩阵乘",
        "torch_bmm_contiguous": "先按原精度转置并连续化权重，再提升到 FP32 进行批量矩阵乘",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    experts, _, k = cfg["shape"]
    p = cfg["other_shape"][0]
    m = cfg["other_shape"][1] if cfg["masked"] else (p + experts - 1) // experts

    def run(a, b, meta, bias=None):
        position = torch.arange(m, device=meta.device, dtype=torch.int32)
        if cfg["masked"]:
            valid = position < meta[:, None]
            x = a
        else:
            # 真实结束位置参与寻址和空专家屏蔽。清单中每位专家至多有 ceil(P/E) 行。
            start = torch.cat((meta.new_zeros((1,)), meta[:-1]))
            slots = start[:, None] + position
            valid = slots < meta[:, None]
            indices = slots.clamp_max(p - 1).flatten().long()
            x = torch.index_select(a, 0, indices).reshape(experts, m, k)
        parts = []
        for rows, weights in zip(x.chunk(cfg["chunks"]), b.chunk(cfg["chunks"])):
            if variant == "torch_bmm_view":
                w = weights.float().transpose(1, 2)
            else:
                w = weights.transpose(1, 2).contiguous().float()
            parts.append(torch.bmm(rows.float(), w))
            del w
        out = torch.cat(parts) if len(parts) > 1 else parts[0]
        if bias is not None:
            out = out + bias.float().unsqueeze(1)
        if cfg["activation"]:
            gate, up = out[..., ::2].clamp_max(7.), out[..., 1::2].clamp(-7., 7.)
            out = (1. + up) * gate * torch.sigmoid(gate * 1.702)
        out = out.masked_fill(~valid.unsqueeze(-1), 0.)
        if not cfg["masked"]:
            # 空专家占位行权重为零，不影响最后一个真实路由。
            compact = out.new_zeros((p, out.shape[-1]))
            out = compact.index_add_(0, indices, out.flatten(0, 1))
        return out.bfloat16()

    return run


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape:
        raise AssertionError("grouped GEMM output shape or dtype")
    # 与 MoEGroupedGemmWorkload 相同，仅比较布局定义的行。分段比较控制 CPU 临时内存。
    if expected.ndim == 3:
        for i, (got, ref) in enumerate(zip(out, expected)):
            n = len(ref) if i % 2 == 0 else len(ref) // 2
            torch.testing.assert_close(got[:n].float(), ref[:n].float(), rtol=.02, atol=.1)
    else:
        for got, ref in zip(out.split(128), expected.split(128)):
            torch.testing.assert_close(got.float(), ref.float(), rtol=.02, atol=.1)

"""MoEGroupedGemmFP8FwdOp。保留原始 E4M3FN 操作数，设备查表后用 FP32 计算。"""
import math

if __package__:
    from .fp8_bytes import decode
else:
    from fp8_bytes import decode


OP = "MoEGroupedGemmFP8FwdOp"
CASES = {}
for label, experts, rows, tokens, hidden, intermediate in (
    ("ds-v3-e8", 8, 128, 768, 7168, 2048),
    *((f"{model}-dec-b{batch}", e, batch, batch, h, n)
      for model, e, h, n in (("ds-v3", 32, 7168, 2048), ("qwen3-235b", 16, 4096, 1536),
                             ("kimi-k2", 48, 7168, 2048))
      for batch in (64, 256)),
):
    for direction, width, dim in (("up", 2 * intermediate, hidden), ("down", hidden, intermediate)):
        name = f"{label}-{direction}" + ("-masked" if experts == 8 else "")
        CASES[name] = dict(shape=[experts, width, dim], other_shape=[experts, rows, dim],
                           tokens=tokens, dtype="float8_e4m3fn", backend="torch")


def _counts(e, tokens):
    # manifest.primitives.moe_masked_routed_metadata。空专家均匀间隔，其余按 2:1 分配。
    idle = round(e * math.exp(-tokens / e))
    empty = {(i * e + e // 2) // idle for i in range(idle)}
    busy = [i for i in range(e) if i not in empty]
    weights = [2 - i % 2 for i in range(len(busy))]
    total = sum(weights)
    sizes = [0] * e
    for i, weight in zip(busy, weights):
        sizes[i] = tokens * weight // total
    order = sorted(range(len(busy)), key=lambda i: -(tokens * weights[i] % total))
    for i in order[:tokens - sum(sizes)]:
        sizes[busy[i]] += 1
    return sizes


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, n, k = cfg["shape"]
    m = cfg["other_shape"][1]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def operand(shape):
        # 原 Call.materialize 先舍入到 E4M3FN，工作负载再乘 0.25 并第二次舍入。
        x = torch.empty(shape, dtype=torch.float8_e4m3fn)
        for part in x.flatten().split(1 << 24):
            part.copy_(torch.randn(part.shape, generator=gen).to(x.dtype).float().mul_(.25))
        return x

    a_shape, b_shape = (e, m, k // 128), (e, n // 128, k // 128)
    a = operand(cfg["other_shape"])
    torch.randn(a_shape, generator=gen)
    b = operand(cfg["shape"])
    torch.randn(b_shape, generator=gen)
    # 两份随机正态尺度由 MoEGroupedGemmFP8Workload.gen_inputs 按原顺序替换。
    a_scale = torch.rand(a_shape, generator=gen).add_(.5)
    b_scale = torch.rand(b_shape, generator=gen).add_(.5)
    sizes = _counts(e, cfg["tokens"])
    meta = torch.tensor(sizes, dtype=torch.int32)

    # 原 ref_program 的 FP32 反量化及矩阵乘，每次仅展开一个专家。
    out = torch.zeros(e, m, n, dtype=torch.bfloat16)
    for i, count in enumerate(sizes):
        if count:
            x = a[i, :count].float() * a_scale[i, :count].repeat_interleave(128, dim=1)
            weight = b[i].float().mul_(b_scale[i].repeat_interleave(128, 0).repeat_interleave(128, 1))
            out[i, :count] = x @ weight.T
            del weight
    out.valid_rows = torch.arange(m) < meta[:, None]
    out.atol = .02 * max(1., k / 1024) ** .5
    return (a, a_scale, b, b_scale, meta), out


def variants(case):
    return {
        "torch_fp8_moe_view": "查表还原分块缩放的 FP8 操作数，直接对转置视图做 FP32 批量矩阵乘",
        "torch_fp8_moe_contiguous": "设备查表和分块缩放后，将权重转置连续化再做 FP32 批量矩阵乘",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    e, n, k = CASES[case]["shape"]
    m = CASES[case]["other_shape"][1]

    def run(a, a_scale, b, b_scale, metadata):
        out = torch.empty(e, m, n, dtype=torch.bfloat16, device=a.device)
        position = torch.arange(m, dtype=torch.int32, device=a.device)
        # 最多同时解码两位专家，最大的查表索引为 2×4096×7168 个 int64。
        for i in range(0, e, 2):
            part = slice(i, i + 2)
            x = decode(a[part]).view(-1, m, k // 128, 128)
            x.mul_(a_scale[part, :, :, None])
            w = decode(b[part]).view(-1, n // 128, 128, k // 128, 128)
            w.mul_(b_scale[part, :, None, :, None])
            weight = w.view(-1, n, k).transpose(1, 2)
            if variant == "torch_fp8_moe_contiguous":
                weight = weight.contiguous()
            result = torch.bmm(x.view(-1, m, k), weight)
            invalid = position >= metadata[part, None]
            out[part] = result.masked_fill_(invalid[..., None], 0.)
            del w, weight, x, result
        return out

    return run


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape or not out.is_contiguous():
        raise AssertionError("expected a contiguous BF16 expert slab")
    valid = expected.valid_rows
    torch.testing.assert_close(out[valid].float(), expected[valid].float(), rtol=.02, atol=expected.atol)

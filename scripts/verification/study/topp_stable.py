"""TopP framework control. Match the x86 CPU reduction order on the worker device.

The frozen oracle can drop low logits even for p=1. Do not short-circuit that
endpoint or use precomputed CPU probabilities. All study widths are SIMD aligned.
"""
import sys

if __package__:
    from .topp import CASES, OP, check, inputs
else:
    from topp import CASES, OP, check, inputs


def variants(case):
    return {
        "torch_lane_amin": "按 CPU 向量分道累加，拆分前缀，归约最低保留概率",
        "torch_lane_gather": "同一分道累加和拆分前缀，按保留数读取边界概率",
    }


def _compensated(x, y, z):
    # x + y*z in FP32. Split the factors (Dekker), restore product and sum
    # roundoff before the final rounding. Here |x| dominates or y*z cancels x.
    p = y * z
    s = x + p
    u, v = y * 4097., z * 4097.
    a, b = u - (u - y), v - (v - z)
    c, d = y - a, z - b
    error = ((a * b - p) + a * d + c * b) + c * d
    return s + (((x - s) + p) + error)


def _weights(x):
    # The x86 softmax kernel uses SLEEF expf_u10. Use its range reduction and
    # coefficients (shibatch/sleef, src/libm/sleefsimdsp.c, xexpf). A plain
    # Tensor.exp() can shift the denominator by one ULP even on the same CPU.
    import torch

    q = (x * 1.44269504).round()
    r = (x - q * .693145751953125) - q * 1.42860676533e-6
    y = .000198527617613 * r + .00139304355253
    for c in (.0083333607763, .041666485369, .16666667163, .5):
        y = y * r + c
    mantissa = 1 + _compensated(r, r * r, y)
    # The finite normal inputs in these workloads need only normal powers of 2.
    scale = ((q.int() + 127) * (1 << 23)).view(torch.float32)
    return torch.where(q < -126, x.exp(), mantissa * scale)


def _probabilities(logits, lanes):
    # PyTorch 2.10 SoftMaxKernel.cpp + cpu/vec/functional_base.h. Accumulate
    # each SIMD lane in input order. A tree over the entire row is different.
    x = logits.float()
    weights = _weights(x - x.amax(-1, keepdim=True))
    blocks = weights.view(len(x), -1, lanes).transpose(0, 1).contiguous()
    total = blocks[0].clone()
    for i in range(1, len(blocks)):
        total.add_(blocks[i])
    if sys.platform == "win32":  # MSVC uses PyTorch's generic horizontal fold.
        denom = total[:, :1]
        for i in range(1, lanes):
            denom = denom + total[:, i:i + 1]
    else:
        denom = total
        while denom.size(1) > 1:
            left, right = denom.chunk(2, dim=1)
            denom = left + right
    inv = denom.reciprocal()
    return weights * (inv + inv * _compensated(1., -denom, inv))


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    lanes = 16 if torch.backends.cpu.get_cpu_capability() == "AVX512" else 8

    def run(logits, p):
        probs = _probabilities(logits, lanes)
        ordered = probs.sort(-1, descending=True).values
        # Accumulate whole multiples of 2^-23 exactly in FP32, then restore
        # the signed residual. This approximates CPU cumsum without FP64.
        whole = (ordered * 2**23).round() * 2**-23
        prefix = whole.cumsum(-1) + (ordered - whole).cumsum(-1) - ordered
        remove = prefix >= p[:, None]
        if variant == "torch_lane_amin":
            boundary = ordered.masked_fill(remove, torch.inf).amin(-1, keepdim=True)
        else:
            count = (~remove).sum(-1, keepdim=True, dtype=torch.int32)
            boundary = ordered.gather(1, (count - 1).clamp_min(0).long())
            boundary = boundary.masked_fill(count == 0, torch.inf)
        return logits.masked_fill(probs < boundary, -torch.inf)

    return run

"""CausalConv1dFwdOp 框架对照。按原始打包序列长度特化，返回输出和新状态，不修改输入。"""
from itertools import accumulate

OP = "CausalConv1dFwdOp"
CASES = {
    label: dict(shape=[sum(lengths), d], lengths=lengths, dtype=dtype, bias=bias, initial=initial,
                backend="torch", large=sum(lengths) == 32768)
    for label, lengths, d, dtype, bias, initial in (
        ("mamba2-2.7b-prefill-4k-bf16", [1024] * 4, 5376, "bfloat16", True, True),
        ("mamba2-2.7b-pf4k-nost-bf16", [1024] * 4, 5376, "bfloat16", True, False),
        ("mamba2-2.7b-prefill-32k-bf16", [4096] * 8, 5376, "bfloat16", True, True),
        ("qwen3-next-pf4k-ragged-fp16", [2500, 1000, 500, 96], 8192, "float16", False, True),
        ("qwen3-next-prefill-32k-fp16", [8192] * 4, 8192, "float16", False, True),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    total, d = cfg["shape"]
    lengths = cfg["lengths"]
    batch = len(lengths)
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x, weight, state = (torch.randn(shape, device="cpu", generator=rng).to(dtype)
                        for shape in ((total, d), (d, 4), (batch, d, 3)))
    weight = weight * .25
    offsets = list(accumulate(lengths, initial=0))
    cu = torch.tensor(offsets, dtype=torch.int32, device="cpu")
    args = (x, weight, state, cu)
    if cfg["bias"]:
        bias = torch.randn(d, device="cpu", generator=rng).to(dtype)
        args += (bias,)
    if cfg["initial"]:
        flags = torch.arange(batch, device="cpu") % 2 == 0
        args += (flags,)
    # causal_conv1d_ref 对每个序列独立补齐历史，返回原参考写入状态缓冲区的值。
    out = torch.empty_like(x)
    updated = state.clone()
    w = weight.float().T
    for i, length in enumerate(lengths):
        history = state[i].T.float() if cfg["initial"] and flags[i] else x.new_zeros((3, d)).float()
        padded = torch.cat((history, x[offsets[i]:offsets[i + 1]].float()))
        acc = sum(w[j] * padded[j:j + length] for j in range(4))
        if cfg["bias"]:
            acc = acc + bias.float()
        out[offsets[i]:offsets[i + 1]] = torch.nn.functional.silu(acc).to(dtype)
        updated[i] = padded[length:].T.to(dtype)
        del acc, padded
    return args, (out, updated)


def variants(case):
    return {
        "torch_tap_sum": "按原序列边界补上三步历史，四项分别乘加",
        "torch_tap_addcmul": "按原序列边界补齐，用 addcmul 累加后三项",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    lengths = cfg["lengths"]
    # 四个连续批次。8 序列的清单每批含两个等长序列，ragged 的四序列每批仅含一个。
    step = len(lengths) // 4

    def run(x, weight, state, cu, *optional):
        bias = optional[0].float() if cfg["bias"] else None
        flags = optional[-1] if cfg["initial"] else None
        w = weight.float()
        outputs, updates = [], []
        for i in range(0, len(lengths), step):
            length = lengths[i]
            history = state[i:i + step].transpose(1, 2)
            if flags is not None:
                history = history * flags[i:i + step, None, None]
            else:
                history = torch.zeros_like(history)
            positions = cu[i:i + step, None] + torch.arange(length, dtype=torch.int32, device=x.device)
            rows = torch.index_select(x, 0, positions.flatten()).view(step, length, -1)
            padded = torch.cat((history, rows), 1).float()
            acc = padded[:, :length] * w[:, 0]
            for j in range(1, 4):
                part = padded[:, j:j + length]
                if variant == "torch_tap_sum":
                    acc = acc + part * w[:, j]
                else:
                    acc = torch.addcmul(acc, part, w[:, j])
            if bias is not None:
                acc = acc + bias
            outputs.append(torch.nn.functional.silu(acc).to(x.dtype).flatten(0, 1))
            updates.append(rows[:, -3:].transpose(1, 2).contiguous())
        return torch.cat(outputs), torch.cat(updates)

    return run


def check(out, expected):
    import torch

    tol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected[0].dtype]
    for actual, ref in zip(out[0].split(128), expected[0].split(128), strict=True):
        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
    # 所有清单序列都长于三步，状态为原序列末三行的精确拷贝。
    torch.testing.assert_close(out[1], expected[1], atol=0, rtol=0)

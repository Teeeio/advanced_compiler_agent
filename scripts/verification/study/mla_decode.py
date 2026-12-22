"""MLADecodeWithKVCacheFwdOp with one shared KV head.

Omit the eight mla-b128 cases. They require 576 MiB to 4.5 GiB of KV and PE
storage alone, prior to the runner's input copies. Keep all other cases intact.
"""
OP = "MLADecodeWithKVCacheFwdOp"
_BOTH = ("float16", "bfloat16")
CASES = {
    f"{label}-{dtype}": dict(
        shape=[batch, length, 1, 512], other_shape=[batch, heads, 512],
        pe=64, dtype=dtype, backend="torch",
    )
    for label, batch, heads, length, types in (
        ("ds-v2-4k", 32, 128, 4096, _BOTH),
        ("ds-v2-32k", 8, 128, 32768, _BOTH),
        ("ds-v3-4k", 16, 128, 4096, ("bfloat16",)),
        ("ds-v3-32k", 4, 128, 32768, ("bfloat16",)),
        ("ds-v3-single-request", 1, 128, 4096, _BOTH),
        ("ds-v3-serving-batch", 12, 128, 6144, _BOTH),
        *((f"mla-tp-b{b}", b, 64, 4096, _BOTH) for b in (1, 2, 6, 64)),
    )
    for dtype in types
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, length, _, d = cfg["shape"]
    h, pe = cfg["other_shape"][1], cfg["pe"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def sample(shape):
        # Call.materialize draws FP32 then casts. Chunk only the flat CPU random
        # stream, on aligned multiples of 16, avoiding a full FP32 cache copy.
        x = torch.empty(shape, device="cpu", dtype=dtype)
        for part in x.flatten().split(1 << 24):
            part.copy_(torch.randn(part.shape, generator=gen, device="cpu", dtype=torch.float32))
        return x

    q, q_pe = sample(cfg["other_shape"]), sample([b, h, pe])
    kv, k_pe = sample(cfg["shape"]), sample([b, length, 1, pe])
    ref = torch.empty_like(q)
    rejected = torch.empty_like(q)
    # MLADecodeWorkload.ref_program uses the latent key itself as V. Evaluate
    # the reference and its required first-input-zeroed control per request.
    for i in range(b):
        value = kv[i, :, 0].float()
        key = torch.cat((value, k_pe[i, :, 0].float()), -1)
        for x, dest in ((q[i], ref), (torch.zeros_like(q[i]), rejected)):
            query = torch.cat((x, q_pe[i]), -1).float()
            scores = torch.einsum("hd,nd->hn", query, key) / (d + pe)**.5
            dest[i] = torch.einsum("hn,nd->hd", scores.softmax(-1), value)
    eps = torch.finfo(dtype).eps
    if torch.allclose(rejected, ref, atol=eps, rtol=eps):
        raise AssertionError("MLA first-input-zeroed control was accepted")
    return (q, q_pe, kv, k_pe), ref


def variants(case):
    return {
        "torch_concat": "拼接内容与位置通道，以一次 FP32 矩阵乘法计算注意力分数",
        "torch_split": "分别计算内容和位置分数并相加，省去 KV 拼接，再按总维度缩放",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    batch, length, _, d = cfg["shape"]
    step = max(1, (1 << 24) // (length * d))
    scale = (d + cfg["pe"])**.5

    def run(q, q_pe, kv, k_pe):
        out = torch.empty_like(q)
        for start in range(0, batch, step):
            rows = slice(start, start + step)
            x, pos = q[rows].float(), q_pe[rows].float()
            value, key_pos = kv[rows, :, 0].float(), k_pe[rows, :, 0].float()
            if variant == "torch_concat":
                key = torch.cat((value, key_pos), -1)
                score = torch.bmm(torch.cat((x, pos), -1), key.transpose(1, 2))
            else:
                score = torch.bmm(x, value.transpose(1, 2))
                score = score + torch.bmm(pos, key_pos.transpose(1, 2))
            out[rows] = torch.bmm((score / scale).softmax(-1), value).to(q.dtype)
        return out

    return run


def check(out, expected):
    import torch

    # All included N_kv are divisible by 64, so the original bound is one eps.
    eps = torch.finfo(expected.dtype).eps
    torch.testing.assert_close(out, expected, atol=eps, rtol=eps, equal_nan=True)

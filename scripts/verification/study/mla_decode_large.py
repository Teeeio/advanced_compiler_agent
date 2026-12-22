"""MLA 解码的 128 请求用例。按批次切分，保留每个请求的完整键轴。"""
if __package__:
    from .mla_decode import OP, check, variants
else:
    from mla_decode import OP, check, variants


CASES = {
    f"mla-b128-{length}-{dtype}": dict(
        shape=[128, length, 1, 512], other_shape=[128, 128, 512],
        pe=64, dtype=dtype, backend="torch", large=True, chunks=length // 1024,
    )
    for length in (4096, 8192, 16384, 32768)
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, length, _, d = cfg["shape"]
    heads, pe = cfg["other_shape"][1], cfg["pe"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 顺序与 MLADecodeCall 相同。按 2^24 个元素切分连续的 FP32 随机流，避免 8 GiB 临时张量。
    def sample(shape):
        x = torch.empty(shape, dtype=dtype, device="cpu")
        for part in x.flatten().split(1 << 24):
            part.copy_(torch.randn(part.shape, generator=gen, dtype=torch.float32, device="cpu"))
        return x

    q, q_pe = sample(cfg["other_shape"]), sample([b, heads, pe])
    kv, k_pe = sample(cfg["shape"]), sample([b, length, 1, pe])
    ref, zeroed = torch.empty_like(q), torch.empty_like(q)
    # 原参考将潜在 KV 同时用作 K 的内容部分和 V。负例只清空第一项，保留位置通道。
    for i in range(b):
        value = kv[i, :, 0].float()
        key = torch.cat((value, k_pe[i, :, 0].float()), dim=-1)
        for content, dst in ((q[i], ref), (torch.zeros_like(q[i]), zeroed)):
            query = torch.cat((content, q_pe[i]), dim=-1).float()
            scores = torch.einsum("hd,nd->hn", query, key) / (d + pe)**0.5
            dst[i] = torch.einsum("hn,nd->hd", scores.softmax(-1), value)
    eps = torch.finfo(dtype).eps
    if torch.allclose(zeroed, ref, atol=eps, rtol=eps):
        raise AssertionError("MLA first-input-zeroed control was accepted")
    return (q, q_pe, kv, k_pe), ref


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    scale = (cfg["shape"][-1] + cfg["pe"])**0.5
    chunks = cfg["chunks"]

    def run(q, q_pe, kv, k_pe):
        out = torch.empty_like(q)
        # 每块最多 2^26 个 KV 元素。两种方法均计入转换、布局和输出回写。
        for x, pos, value, key_pos, target in zip(*(t.chunk(chunks) for t in (q, q_pe, kv, k_pe, out))):
            x, pos = x.float(), pos.float()
            value, key_pos = value[:, :, 0].float(), key_pos[:, :, 0].float()
            if variant == "torch_concat":
                key = torch.cat((value, key_pos), dim=-1)
                scores = torch.bmm(torch.cat((x, pos), dim=-1), key.transpose(1, 2))
            else:
                scores = torch.bmm(x, value.transpose(1, 2))
                scores = scores + torch.bmm(pos, key_pos.transpose(1, 2))
            target.copy_(torch.bmm((scores / scale).softmax(-1), value))
        return out

    return run

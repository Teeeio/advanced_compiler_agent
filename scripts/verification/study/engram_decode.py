"""历史 EngramDecodeFwdOp 交付版四例。归一化保持 FP32，短缓存左填充后再更新。"""

OP = "EngramDecodeFwdOp"
CASES = {
    f"{label}-{dtype}": dict(shape=[b, mem], d=d, conv_len=length, max_conv_len=capacity,
                             dilation=dilation, dtype=dtype, eps=1e-6, backend="torch")
    for label, b, mem, d, length, capacity, dilation, dtype in (
        ("serving-b1", 1, 512, 256, 12, 12, 3, "float16"),
        ("serving-b4", 4, 1024, 512, 20, 20, 5, "float16"),
        ("serving-b8", 8, 512, 256, 18, 18, 3, "bfloat16"),
        ("decode-partial-cache", 2, 512, 256, 5, 12, 3, "float16"),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, mem = cfg["shape"]
    d, length, capacity = cfg["d"], cfg["conv_len"], cfg["max_conv_len"]
    opts = dict(device="cpu", dtype=getattr(torch, cfg["dtype"]))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    embed = torch.randn(b, mem, generator=rng, **opts) * 0.1
    hidden = torch.randn(b, d, generator=rng, **opts)
    cache = torch.randn(b, length, d, generator=rng, **opts) * 0.1
    wk, wv = (torch.randn(mem, d, generator=rng, **opts) * 0.02 for _ in range(2))
    wh, wg = torch.ones(d, **opts), torch.ones(d, **opts)
    taps = torch.randn(4, d, generator=rng, **opts) * 0.02

    # tilelang-mlir-ascend-950/examples/TileOPs/tileops/workloads/sequence_modeling.py
    # engram_decode_step_torch 只在两个输出上舍入。短缓存也返回 max_conv_len 行。
    def rms(x, w):
        return x * (x.square().mean(-1, keepdim=True) + cfg["eps"]).rsqrt() * w.float()

    k = embed.float() @ wk.float()
    v = embed.float() @ wv.float()
    dot = (rms(hidden.float(), wh) * rms(k, wh)).sum(-1, keepdim=True)
    gated = (dot / d**0.5).sigmoid() * v
    vn = rms(gated, wg)
    padded = torch.nn.functional.pad(cache, (0, 0, capacity - length, 0))
    conv = torch.zeros_like(vn)
    for i in range(3):
        pos = capacity - (3 - i) * cfg["dilation"]
        conv += taps[i].float() * padded[:, pos].float()
    conv += taps[3].float() * vn
    y = torch.nn.functional.silu(conv) + gated
    new_cache = torch.cat((padded[:, 1:], vn[:, None].to(cache.dtype)), dim=1)
    return (embed, hidden, cache, wk, wv, wh, wg, taps), (y.to(hidden.dtype), new_cache)


def variants(case):
    return {
        "torch_separate_kv": "两次 FP32 投影，按扩张间距读取三段历史与当前值",
        "torch_join_kv": "调用内拼接投影权重，一次 FP32 矩阵乘得到 K、V",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    d, length, capacity = cfg["d"], cfg["conv_len"], cfg["max_conv_len"]
    dilation = cfg["dilation"]

    def run(embed, hidden, cache, wk, wv, wh, wg, taps):
        e = embed.float()
        if variant == "torch_join_kv":
            k, v = (e @ torch.cat((wk, wv), dim=1).float()).chunk(2, dim=1)
        else:
            k, v = e @ wk.float(), e @ wv.float()
        h = hidden.float()
        hn = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + cfg["eps"]) * wh.float()
        kn = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + cfg["eps"]) * wh.float()
        gated = ((hn * kn).sum(-1, keepdim=True) / d**0.5).sigmoid() * v
        vn = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + cfg["eps"]) * wg.float()
        if length < capacity:
            cache = torch.nn.functional.pad(cache, (0, 0, capacity - length, 0))
        weights = taps.float()
        conv = cache[:, -3 * dilation].float() * weights[0]
        conv = conv + cache[:, -2 * dilation].float() * weights[1]
        conv = conv + cache[:, -dilation].float() * weights[2] + vn * weights[3]
        y = torch.nn.functional.silu(conv) + gated
        return y.to(hidden.dtype), torch.cat((cache[:, 1:], vn[:, None].to(cache.dtype)), 1)

    return run


def check(out, expected):
    import torch

    atol = 0.05 if expected[0].dtype == torch.float16 else 0.1
    torch.testing.assert_close(out, expected, atol=atol, rtol=0.05)
    torch.testing.assert_close(out[1][:, :-1], expected[1][:, :-1], atol=0, rtol=0)

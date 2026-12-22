"""EngramGateConvFwdOp 框架对照。取历史首组与 Ascend 前向清单相交的三个唯一 ID。"""

OP = "EngramGateConvFwdOp"
CASES = {
    f"train-s{length}-{dtype}": dict(shape=[m, length, d], dtype=dtype, eps=1e-6, backend="torch")
    for m, length, d, dtype in ((2, 64, 512, "float16"), (1, 128, 256, "bfloat16"), (3, 96, 768, "bfloat16"))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    shape = cfg["shape"]
    d = shape[-1]
    opts = dict(dtype=getattr(torch, cfg["dtype"]), device="cpu")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    h, k, v = (torch.randn(shape, generator=rng, **opts) * scale for scale in (1., .1, .1))
    wh, wv = torch.ones(d, **opts), torch.ones(d, **opts)
    w = torch.randn(4, d, generator=rng, **opts) * .02

    def rms(x, weight):
        inv = (x.float().square().mean(-1, keepdim=True) + cfg["eps"]).rsqrt()
        return x.float() * inv * weight.float(), inv.squeeze(-1)

    # 与 engram_gate_conv_fwd_torch 一致，第三次 RMSNorm 的输入先舍入到原精度。
    hn, rh = rms(h, wh)
    kn, rk = rms(k, wh)
    alpha = ((hn * kn).sum(-1, keepdim=True) / d**.5).sigmoid()
    gated = alpha * v.float()
    vn, rv = rms(gated.to(h.dtype), wv)
    padded = torch.nn.functional.pad(vn.transpose(1, 2), (3, 0))
    conv = torch.nn.functional.conv1d(padded, w.float().T.unsqueeze(1), groups=d).transpose(1, 2)
    y = torch.nn.functional.silu(conv) + gated
    return (h, k, v, wh, wv, w), (y.to(h.dtype), gated.to(h.dtype), alpha.squeeze(-1), rh, rk, rv)


def variants(case):
    return {
        "torch_four_taps": "四个因果位置分别乘权重，再逐项累加",
        "torch_addcmul": "首位置乘权重，余下三项用 addcmul 累加",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, length, d = cfg["shape"]

    def run(h, k, v, wh, wv, w):
        h32, k32 = h.float(), k.float()
        rh = torch.rsqrt(h32.square().mean(-1) + cfg["eps"])
        rk = torch.rsqrt(k32.square().mean(-1) + cfg["eps"])
        left = h32 * rh.unsqueeze(-1) * wh.float()
        right = k32 * rk.unsqueeze(-1) * wh.float()
        alpha = torch.sigmoid((left * right).sum(-1) / d**.5)
        gated = alpha.unsqueeze(-1) * v.float()
        rounded = gated.to(h.dtype)
        rv = torch.rsqrt(rounded.float().square().mean(-1) + cfg["eps"])
        vn = rounded.float() * rv.unsqueeze(-1) * wv.float()
        padded = torch.nn.functional.pad(vn, (0, 0, 3, 0))
        taps = w.float()
        conv = padded[:, :length] * taps[0]
        for i in range(1, 4):
            part = padded[:, i:i + length]
            if variant == "torch_four_taps":
                conv = conv + part * taps[i]
            else:
                conv = torch.addcmul(conv, part, taps[i])
        y = torch.nn.functional.silu(conv) + gated
        return y.to(h.dtype), rounded, alpha, rh, rk, rv

    return run


def check(out, expected):
    import torch

    atol = .1 if expected[0].dtype == torch.float16 else .2
    torch.testing.assert_close(out, expected, atol=atol, rtol=.1)

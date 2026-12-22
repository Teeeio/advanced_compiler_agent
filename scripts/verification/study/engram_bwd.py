"""EngramGateConvBwdOp。仅取与反向优化日志耗时相符的第二组训练用例。"""

OP = "EngramGateConvBwdOp"
CASES = {
    f"train-s{length}-{dtype} #2": dict(shape=[m, length, d], dtype=dtype, eps=1e-6, backend="torch")
    for m, length, d, dtype in ((2, 64, 512, "float16"), (1, 128, 256, "bfloat16"), (3, 96, 768, "bfloat16"))
}


def inputs(case, seed):
    import torch
    import torch.nn.functional as F

    cfg = CASES[case]
    shape = cfg["shape"]
    d = shape[-1]
    opts = dict(device="cpu", dtype=getattr(torch, cfg["dtype"]))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    h, k, v = (torch.randn(shape, generator=rng, **opts) * scale for scale in (1.0, 0.1, 0.1))
    wh, wv = torch.ones(d, **opts), torch.ones(d, **opts)
    w = torch.randn(4, d, generator=rng, **opts) * 0.02
    dy = torch.randn(shape, generator=rng, **opts) * 0.1

    def rms(x, weight):
        inv = (x.square().mean(-1, keepdim=True) + cfg["eps"]).rsqrt()
        return x * inv * weight, inv.squeeze(-1)

    # ref_engram_gate_conv_bwd 在 CPU 对全 FP32 的前向求导。实际传给算子的 vhat
    # 和 rrms_v 则按 EngramGateConvBwdWorkload 先将门控结果舍入至输入精度。
    with torch.enable_grad():
        params = [t.float().detach().requires_grad_(True) for t in (h, k, v, wh, wv, w)]
        hf, kf, vf, whf, wvf, wf = params
        hn, rh = rms(hf, whf)
        kn, rk = rms(kf, whf)
        alpha = ((hn * kn).sum(-1, keepdim=True) / d**0.5).sigmoid()
        gated = alpha * vf
        vn, _ = rms(gated, wvf)
        padded = F.pad(vn.transpose(1, 2), (3, 0))
        conv = F.conv1d(padded, wf.T.unsqueeze(1), groups=d).transpose(1, 2)
        grads = torch.autograd.grad(F.silu(conv) + gated, params, dy.float())
    vhat = gated.detach().to(h.dtype)
    _, rv = rms(vhat.float(), wv.float())
    saved = (vhat, alpha.detach().squeeze(-1), rh.detach(), rk.detach(), rv)
    expected = tuple(g.to(h.dtype) for g in grads[:3]) + grads[3:]
    return (dy, h, k, v, wh, wv, w, *saved), expected


def variants(case):
    return {
        "torch_four_taps": "按四个因果位置重算卷积，逆序传播输入梯度，分别归约权重梯度",
        "torch_addcmul": "卷积及其转置用 addcmul 累加，仍用 FP32 归约三组权重梯度",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    _, length, d = CASES[case]["shape"]

    def accumulate(acc, values, tap):
        if variant == "torch_addcmul":
            return torch.addcmul(acc, values, tap)
        return acc + values * tap

    def run(dy, h, k, v, wh, wv, w, vhat, alpha, rh, rk, rv):
        dy = dy.float()
        wh, wv, w = wh.float(), wv.float(), w.float()
        rh, rk, rv, alpha = (t.unsqueeze(-1) for t in (rh, rk, rv, alpha))
        vn = vhat.float() * rv
        padded = torch.nn.functional.pad(vn * wv, (0, 0, 3, 0))
        window = [padded[:, i:i + length] for i in range(4)]
        conv = window[0] * w[0]
        for i in range(1, 4):
            conv = accumulate(conv, window[i], w[i])
        sig = conv.sigmoid()
        dc = dy * sig * (1.0 + conv * (1.0 - sig))
        dw = torch.stack([(dc * x).sum((0, 1)) for x in window])
        # 正向左侧补零，反向输出梯度在右侧补零，避免相邻批次串入历史。
        future = torch.nn.functional.pad(dc, (0, 0, 0, 3))
        grad = dc * w[3]
        for i in range(1, 4):
            grad = accumulate(grad, future[:, i:i + length], w[3 - i])
        dwv = (grad * vn).sum((0, 1))
        gv = grad * wv
        dg = dy + rv * (gv - vn * (gv * vn).mean(-1, keepdim=True))
        dv = dg * alpha
        dot_grad = (dg * v.float()).sum(-1, keepdim=True) * alpha * (1.0 - alpha) / d**0.5
        hn, kn = h.float() * rh, k.float() * rk
        gh, gk = dot_grad * (kn * wh), dot_grad * (hn * wh)
        dwh = (gh * hn + gk * kn).sum((0, 1))
        gh, gk = gh * wh, gk * wh
        dh = rh * (gh - hn * (gh * hn).mean(-1, keepdim=True))
        dk = rk * (gk - kn * (gk * kn).mean(-1, keepdim=True))
        return dh.to(h.dtype), dk.to(k.dtype), dv.to(v.dtype), dwh, dwv, dw

    return run


def check(out, expected):
    import torch

    atol = 0.2 if expected[0].dtype == torch.float16 else 0.3
    torch.testing.assert_close(out, expected, atol=atol, rtol=0.2)

"""MHCPreFwdOp 的四路框架对照。清单固定三个 alpha 为 1，执行一轮 Sinkhorn。"""
import math

OP = "MHCPreFwdOp"
CASES = {
    f"hidden-{width}": dict(shape=[batch, width * 4], streams=4, q=24, dtype="bfloat16", backend="torch")
    for batch, width in ((1, 1280), (2, 1920), (4, 2560))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    batch, channels = cfg["shape"]
    n = cfg["streams"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    phi = torch.randn(channels, cfg["q"], device="cpu", generator=rng)
    x = torch.randn(batch, channels, dtype=torch.bfloat16, device="cpu", generator=rng)
    bias = torch.randn(cfg["q"], device="cpu", generator=rng)
    # mhc_pre_ref 在 BF16 中平方、求和和开方，FP32 逐样本做投影。
    rms = (x * x).sum(1).sqrt() / math.sqrt(channels) + 1e-4
    projection = torch.stack([row.float() @ phi for row in x])
    pre = torch.sigmoid(projection[:, :n] / rms[:, None] + bias[:n])
    post = 2 * torch.sigmoid(projection[:, n:2 * n] / rms[:, None] + bias[n:2 * n])
    mixing = projection[:, 2 * n:].reshape(batch, n, n) / rms[:, None, None] + bias[2 * n:].reshape(n, n)
    mixing = (mixing - mixing.max(-1, keepdim=True).values).exp()
    mixing = mixing / (mixing.sum(-1, keepdim=True) + 0.02)
    mixing = mixing / (mixing.sum(-2, keepdim=True) + 0.02)
    streams = x.float().reshape(batch, n, -1)
    residual = torch.stack([mixing[i] @ streams[i] for i in range(batch)])
    layer = torch.stack([pre[i] @ streams[i] for i in range(batch)])
    return (phi, x, bias), (residual.flatten(1).bfloat16(), layer.bfloat16(), post)


def variants(case):
    return {
        "torch_separate_bmm": "分别计算四路残差和单路主干的 FP32 批量矩阵乘法",
        "torch_stacked_bmm": "将四路残差与主干系数拼成五行，合并批量矩阵乘法",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    batch, channels = CASES[case]["shape"]
    n = CASES[case]["streams"]

    def run(phi, x, bias):
        rms = x.square().sum(1, keepdim=True).sqrt() / math.sqrt(channels) + 1e-4
        values = x.float()
        h = (values @ phi) / rms + bias
        pre, post, mix = h.split((n, n, n * n), dim=1)
        pre = pre.sigmoid().unsqueeze(1)
        mix = mix.reshape(batch, n, n)
        mix = (mix - mix.amax(-1, keepdim=True)).exp()
        for axis in (-1, -2):
            mix = mix / (mix.sum(axis, keepdim=True) + .02)
        streams = values.reshape(batch, n, -1)
        if variant == "torch_stacked_bmm":
            joined = torch.bmm(torch.cat((mix, pre), 1), streams)
            residual, main = joined[:, :n], joined[:, n]
        else:
            residual = torch.bmm(mix, streams)
            main = torch.bmm(pre, streams).squeeze(1)
        return residual.flatten(1).bfloat16(), main.bfloat16(), 2 * post.sigmoid()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

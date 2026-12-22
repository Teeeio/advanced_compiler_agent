"""当前昇腾清单的分类采样。台账短名只关联规格，历史随机输入与计时不可复原。"""
from math import gcd
from zlib import crc32

if __package__:
    from .sampling_chain import _cpu_draw, _follows, _uniforms
else:
    from sampling_chain import _cpu_draw, _follows, _uniforms

OP = "SamplingFromProbsFwdOp"
CASES = {
    alias: dict(manifest_id=label, shape=[b, v], dtype="float32", backend="torch")
    for alias, label, b, v in (
        ("b1", "llama-8b-b1", 1, 128256),
        ("b64", "llama-8b-b64", 64, 128256),
        ("b256", "llama-8b-b256", 256, 128256),
        ("qwen-b128", "qwen3-235b-b128", 128, 151936),
        ("gpt-b64", "gpt-oss-120b-b64", 64, 201088),
        ("ds-b17", "ds-v3-b17", 17, 129280),
        ("llama2-b100", "llama2-7b-b100", 100, 32000),
    )
}


def inputs(case, seed):
    import torch

    batch, vocab = CASES[case]["shape"]
    rng = torch.Generator().manual_seed(seed)
    probs = torch.randn(batch, vocab, generator=rng, dtype=torch.float32).softmax(-1)
    key, offset = [torch.randint(0, 8, (1,), generator=rng) for _ in range(2)]
    # 当前清单的正态 logits 经 softmax 后所有列均为正，独立用 FP64 逆 CDF 作参考。
    u = torch.tensor([_cpu_draw(int(key), int(offset), row, 0) for row in range(batch)])
    cdf = probs.double().cumsum(-1)
    indices = torch.searchsorted(cdf, u[:, None] * cdf[:, -1:], right=True)
    return (probs, key, offset), indices[:, 0].int()


def variants(case):
    return {
        "torch_cdf": "按整行 FP32 前缀和逆变换抽样，排除零权重",
        "torch_cdf_blocks": "按 128 列块求和后定位命中块，仅对命中块逐列计算前缀和",
    }


def _locate(weights, cdf, point):
    import torch

    positive = weights > 0
    hit = (cdf > point) & positive
    first = hit.int().argmax(-1)
    last = weights.size(1) - 1 - positive.int().flip(-1).argmax(-1)
    return torch.where(hit.any(-1), first, last)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(probs, seed, offset):
        batch, vocab = probs.shape
        u = _uniforms(seed, offset, batch, 1)
        if variant == "torch_cdf":
            cdf = probs.cumsum(-1)
            return _locate(probs, cdf, u * cdf[:, -1:]).int()

        # 统计试验的词表只有 64 列，仍用同一个候选实现。
        width = gcd(vocab, 128)
        blocks = probs.view(batch, -1, width)
        mass = blocks.sum(-1)
        cdf = mass.cumsum(-1)
        point = u * cdf[:, -1:]
        block = _locate(mass, cdf, point)
        prefix = torch.cat((torch.zeros_like(cdf[:, :1]), cdf[:, :-1]), 1)
        residual = point - prefix.gather(1, block[:, None])
        index = torch.arange(batch, device=probs.device) * blocks.size(1) + block
        selected = blocks.view(-1, width).index_select(0, index)
        return (block * width + _locate(selected, selected.cumsum(-1), residual)).int()

    return run


def check(out, expected, inputs):
    import torch

    # SamplingFromProbsWorkload 要求正概率支持与统计分布，不要求不同实现逐 token 相同。
    probs = inputs[0]
    if out.dtype != torch.int32 or out.shape != expected.shape:
        raise AssertionError("invalid sample layout")
    if not ((out >= 0) & (out < probs.size(1))).all():
        raise AssertionError("sample outside vocabulary")
    if not (probs.gather(1, out.long()[:, None]) > 0).all():
        raise AssertionError("sample outside positive support")


def probe(fn, inputs, device="npu"):
    """计时外检查整批确定性和原清单独立的 65536 次抽样试验。"""
    import torch

    args = tuple(t.to(device) for t in inputs)
    if not torch.equal(fn(*args).cpu(), fn(*args).cpu()):
        raise AssertionError("same input produced different draws")
    rng = torch.Generator().manual_seed(1235 ^ crc32(b"SamplingFromProbsWorkload:distribution"))
    weights = torch.rand(64, generator=rng)
    weights[::4] = 0
    share = weights / weights.sum()
    trial = share.expand(65536, 64).contiguous()
    tokens = fn(trial.to(device), *args[1:]).cpu()
    if tokens.shape != (65536,) or tokens.dtype != torch.int32 or not ((tokens >= 0) & (tokens < 64)).all():
        raise AssertionError("invalid distribution outputs")
    _follows(tokens, share)

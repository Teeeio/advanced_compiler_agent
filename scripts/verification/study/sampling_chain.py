"""链式采样的双种子框架对照。保留原始 Philox 接受流，按分布核验残差抽样。"""
import random
from zlib import crc32

OP = "ChainSpeculativeSamplingFwdOp"
# 原交付 tests/benchmark/bench_chain_speculative_sampling.py 的 ID 为 label-dtype。
CASES = {
    f"{name}-float32": dict(shape=[b, n, v], other_shape=[b, n + 1, v], dtype="float32", backend="torch")
    for name, b, n, v in (
        ("llama-8b-b16-n4", 16, 4, 128256),
        ("llama-8b-b64-n4", 64, 4, 128256),
        ("ds-v3-mtp-n1", 64, 1, 129280),
        ("ds-v3-mtp-n3", 64, 3, 129280),
        ("qwen3-235b-eagle-n5", 32, 5, 151936),
        ("llama-8b-b17-n8", 17, 8, 128256),
        ("llama2-7b-b256-n1", 256, 1, 32000),
    )
}
MASK = 0xFFFFFFFF


def _cpu_draw(seed, offset, row, draw):
    # 独立地用 Python 整数逐个计数器计算 Philox4x32-10。
    x, y, z, w = draw, row, offset & MASK, offset >> 32
    for i in range(10):
        lo = x * 0xD2511F53
        hi = z * 0xCD9E8D57
        x = (hi >> 32) ^ y ^ ((seed + i * 0x9E3779B9) & MASK)
        z = (lo >> 32) ^ w ^ (((seed >> 32) + i * 0xBB67AE85) & MASK)
        y, w = hi & MASK, lo & MASK
    return (x >> 8) * 2.0**-24


def inputs(case, seed):
    import torch

    batch, n, vocab = CASES[case]["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    stream = random.Random(1235 ^ crc32(f"{OP}:draft_token_ids".encode()))
    draft = torch.randn(batch, n, vocab, generator=rng).softmax(-1)
    ids = torch.tensor([[stream.randrange(vocab) for _ in range(n)] for _ in range(batch)], dtype=torch.int32)
    target = torch.randn(batch, n + 1, vocab, generator=rng).softmax(-1)
    key, offset = [torch.randint(0, 8, (1,), generator=rng) for _ in range(2)]
    uniforms = torch.tensor([[_cpu_draw(int(key), int(offset), r, j) for j in range(n + 1)]
                             for r in range(batch)], dtype=torch.float32)
    tokens = torch.full((batch, n + 1), -1, dtype=torch.int32)
    accepted = torch.empty(batch, dtype=torch.int32)
    for row in range(batch):
        stop = 0
        while stop < n:
            idx = ids[row, stop]
            if uniforms[row, stop] * draft[row, stop, idx] >= target[row, stop, idx]:
                break
            tokens[row, stop] = idx
            stop += 1
        accepted[row] = stop
        weight = target[row, stop]
        if stop < n:
            weight = (weight - draft[row, stop]).clamp_min(0)
        cdf = weight.double().cumsum(0)
        tokens[row, stop] = torch.searchsorted(cdf, cdf[-1] * uniforms[row, -1], right=True)
    return (draft, ids, target, key, offset), (tokens, accepted)


def _uniforms(seed, offset, rows, draws):
    import torch

    # 与 workloads/sampling.py 的计数器和 16 位分段乘法一致，避免有符号溢出。
    def parts(a, m):
        low, high = (a & 65535) * m, (a >> 16) * m
        mid = low + ((high & 65535) << 16)
        return ((high >> 16) + (mid >> 32)) & MASK, mid & MASK

    x = torch.arange(draws, device=seed.device).expand(rows, draws)
    y = torch.arange(rows, device=seed.device)[:, None].expand(rows, draws)
    z, w = (offset & MASK).expand_as(x), ((offset >> 32) & MASK).expand_as(x)
    a, b = seed & MASK, (seed >> 32) & MASK
    for _ in range(10):
        hi0, lo0 = parts(x, 0xD2511F53)
        hi1, lo1 = parts(z, 0xCD9E8D57)
        x, y, z, w = hi1 ^ y ^ a, lo1, hi0 ^ w ^ b, lo0
        a, b = (a + 0x9E3779B9) & MASK, (b + 0xBB67AE85) & MASK
    return (x >> 8).float() * 2.0**-24


def variants(case):
    return {"torch_chain_pad": "补零草稿后按拒绝位置取行",
            "torch_chain_index": "展平行索引，只为整链接受的请求清零所选草稿"}


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)

    def run(draft, ids, target, seed, offset):
        b, n, v = draft.shape
        u = _uniforms(seed, offset, b, n + 1)
        chosen = ids.long().unsqueeze(-1)
        reject = u[:, :n] * draft.gather(2, chosen).squeeze(-1) >= target[:, :n].gather(2, chosen).squeeze(-1)
        pos = torch.arange(n + 1, device=ids.device, dtype=torch.int32)[None]
        stop = torch.where(reject, pos[:, :n], n).amin(1)
        if variant == "torch_chain_pad":
            padded = torch.cat((draft, torch.zeros_like(draft[:, :1])), 1)
            at = stop.long()[:, None, None].expand(b, 1, v)
            weight = (target.gather(1, at) - padded.gather(1, at)).squeeze(1)
        else:
            row = torch.arange(b, device=ids.device)
            proposal = draft.view(-1, v).index_select(0, row * n + stop.clamp_max(n - 1))
            weight = target.view(-1, v).index_select(0, row * (n + 1) + stop)
            weight = weight - proposal.masked_fill((stop == n)[:, None], 0)

        weight = weight.clamp_min(0)
        cdf = weight.cumsum(-1)
        hit = (cdf > u[:, n:] * cdf[:, -1:]) & (weight > 0)
        first = hit.int().argmax(-1)
        last = v - 1 - (weight > 0).int().flip(-1).argmax(-1)
        draw = torch.where(hit.any(-1), first, last).int()[:, None]
        prefix = torch.cat((ids, torch.full_like(ids[:, :1], -1)), 1)
        out = torch.where(pos < stop[:, None], prefix, torch.where(pos == stop[:, None], draw, -1))
        return out, stop

    return run


def check(out, expected, inputs):
    import torch

    draft, ids, target, _, _ = inputs
    tokens, accepted = out
    b, n, v = draft.shape
    # 交付测试要求每一行的接受长度准确，严于原始统计计数检查。
    if not torch.equal(accepted, expected[1]):
        raise AssertionError("accepted length changed")
    pos = torch.arange(n + 1)[None]
    prefix = pos[:, :n] < accepted[:, None]
    if not torch.equal(tokens[:, :n][prefix], ids[prefix]) or not torch.equal(tokens == -1, pos > accepted[:, None]):
        raise AssertionError("invalid prefix or padding")
    if not (target[:, :n].gather(2, ids.long().unsqueeze(-1)).squeeze(-1)[prefix] > 0).all():
        raise AssertionError("accepted token outside target support")
    rows = torch.arange(b)
    draw = tokens[rows, accepted.long()].long()
    if not ((draw >= 0) & (draw < v)).all():
        raise AssertionError("token outside vocabulary")
    remaining = target[rows, accepted.long(), draw]
    rejected = accepted < n
    remaining[rejected] -= draft[rows[rejected], accepted[rejected].long(), draw[rejected]]
    if not (remaining > 0).all():
        raise AssertionError("draw outside residual support")


def _follows(values, probs):
    import torch

    total = values.numel()
    counts = torch.bincount(values.long(), minlength=probs.numel()).double()
    p = probs.double()
    if not ((counts - total * p).abs() <= 6 * (total * p * (1 - p)).sqrt() + 5 * (p > 0)).all():
        raise AssertionError("sampling distribution outside the original six-sigma bound")


def probe(fn, inputs, device="npu"):
    """在计时之外用同一个候选验证全尺寸重复性和原清单固定的 65536 行统计试验。"""
    import torch

    args = tuple(x.to(device) for x in inputs)
    first, second = fn(*args), fn(*args)
    if not all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(first, second, strict=True)):
        raise AssertionError("same input produced different draws")
    del args

    rng = torch.Generator().manual_seed(1235 ^ crc32(b"ChainSpeculativeSamplingWorkload:chain-distribution"))
    size = 65536
    draft = torch.rand(2, 16, generator=rng) ** 3
    draft /= draft.sum(-1, keepdim=True)
    target = torch.rand(3, 16, generator=rng) ** 3
    target /= target.sum(-1, keepdim=True)
    ids = torch.multinomial(draft, size, replacement=True, generator=rng).T.int().contiguous()
    test = (draft.expand(size, 2, 16).contiguous(), ids, target.expand(size, 3, 16).contiguous(), *inputs[-2:])
    tokens, accepted = (t.cpu() for t in fn(*(x.to(device) for x in test)))
    if tokens.dtype != torch.int32 or accepted.dtype != torch.int32 or not ((accepted >= 0) & (accepted <= 2)).all():
        raise AssertionError("invalid distribution outputs")
    prefix = torch.arange(2)[None] < accepted[:, None]
    if not torch.equal(tokens[:, :2][prefix], ids[prefix]) or not (tokens[torch.arange(3)[None] > accepted[:, None]] == -1).all():
        raise AssertionError("invalid sampled prefix or padding")
    for stop in range(3):
        weight = target[stop] if stop == 2 else (target[stop] - draft[stop]).clamp_min(0)
        _follows(tokens[accepted == stop, stop], weight / weight.sum())
    _follows(tokens[:, 0], target[0])
    kept = torch.minimum(draft, target[:2])
    a, b = kept.sum(-1)
    for step in range(2):
        _follows(ids[accepted > step, step], kept[step] / kept[step].sum())
    _follows(accepted, torch.stack((1 - a, a * (1 - b), a * b)))

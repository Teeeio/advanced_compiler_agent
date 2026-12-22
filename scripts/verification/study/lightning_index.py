"""FP8LightningIndexerFwdOp 的三个 BF16 输入用例。仅对照原框架参考，不执行 FP8 量化或内核。"""
OP = "FP8LightningIndexerFwdOp"
CASES = {
    label + "-bfloat16": dict(shape=[1, s, 32, 64], other_shape=[1, kv, 1, 64], segment=segment,
                               first=first, backend="torch", dtype="bfloat16", chunks=min(s, segment)//512,
                               large=kv == 32768)
    for label, s, kv, segment, first in (
        ("chunk-prefill", 8192, 32768, 512, 24576),
        ("short-prefill", 2048, 2048, 2048, 0),
        ("context-chunk", 3072, 8192, 8192, 5120),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    _, s, h, _ = cfg["shape"]
    kv = cfg["other_shape"][1]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # 原清单先生成 Q、K、权重，FP8LightningIndexerCall 随后用同一随机流重新抽取 Q、K。
    for name in ("shape", "other_shape"):
        torch.randn(cfg[name], generator=rng)
    weights = torch.randn(s, h, generator=rng)
    q, k = (torch.randn(cfg[name], generator=rng).bfloat16() for name in ("shape", "other_shape"))
    pos = torch.arange(cfg["first"], cfg["first"] + s, dtype=torch.int32)
    ks = pos - pos % cfg["segment"]
    ke = pos + 1

    # 与原 CPU 参考相同的 FP32 点积、ReLU 和加权归约。仅略过整片都不可见的键。
    out = torch.full((1, s, kv, 1), -torch.inf, dtype=torch.float32)
    key = k[0, :, 0].float()
    for start in range(0, s, 64):
        stop = min(start + 64, s)
        rows = slice(start, stop)
        lo, hi = int(ks[start]), int(ke[stop-1])
        cols = torch.arange(lo, hi)
        visible = (cols >= ks[rows, None]) & (cols < ke[rows, None])
        scores = torch.einsum("shd,nd->hsn", q[0, rows].float(), key[lo:hi])
        logits = (scores.relu() * weights[rows].T[..., None]).sum(0)
        out[0, rows, lo:hi, 0] = logits.masked_fill(~visible, -torch.inf)
    return (q, k, weights, ks, ke), (out,)


def variants(case):
    return {
        "torch_bf16_index_sum": "BF16 输入升至 FP32，分段取键，逐头乘权重再求和",
        "torch_bf16_index_bmm": "BF16 输入升至 FP32，分段取键，用批量矩阵乘法归约各头",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, s, h, d = cfg["shape"]
    kv = cfg["other_shape"][1]
    segment = cfg["segment"]
    length = min(s, segment)
    batch = s // length
    begin = cfg["first"] // segment * segment
    step = length // cfg["chunks"]

    def run(q, k, weights, ks, ke):
        # 三个规格要么在单个请求内，要么覆盖若干对齐的等长完整请求。
        query = q.reshape(batch, length, h, d).float()
        keys = k[0, begin:begin+batch*segment, 0].reshape(batch, segment, d).float().transpose(1, 2)
        gain = weights.reshape(batch, length, h)
        cols = torch.arange(begin, begin + batch*segment, dtype=torch.int32, device=q.device).view(batch, 1, segment)
        starts, ends = ks.view(batch, length, 1), ke.view(batch, length, 1)
        out = torch.full((batch, length, kv), -torch.inf, dtype=torch.float32, device=q.device)
        for start in range(0, length, step):
            rows = slice(start, start + step)
            x = query[:, rows].reshape(batch, step*h, d)
            scores = torch.bmm(x, keys).relu_().view(batch*step, h, segment)
            w = gain[:, rows].reshape(batch*step, 1, h)
            if variant == "torch_bf16_index_sum":
                logits = scores.mul_(w.transpose(1, 2)).sum(1)
            else:
                logits = torch.bmm(w, scores)
            valid = (cols >= starts[:, rows]) & (cols < ends[:, rows])
            logits = logits.view(batch, step, segment).masked_fill_(~valid, -torch.inf)
            for i in range(batch):
                lo = begin + i * segment
                out[i, rows, lo:lo+segment] = logits[i]
        return (out.view(1, s, kv, 1),)

    return run


def check(out, expected):
    import torch

    # 原 assert_normalized_error 对完整输出归一化。无效窗口必须仍为相同的负无穷。
    (got,), (ref,) = out, expected
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError("logit shape or dtype mismatch")
    error = torch.zeros((), dtype=torch.float64)
    energy = torch.zeros_like(error)
    for a, b in zip(got.reshape(-1).split(1 << 20), ref.reshape(-1).split(1 << 20), strict=True):
        a, b = a.double(), b.double()
        finite = torch.isfinite(a)
        if not torch.equal(finite, torch.isfinite(b)):
            raise AssertionError("nonfinite mask mismatch")
        torch.testing.assert_close(a.masked_fill(finite, 0), b.masked_fill(finite, 0),
                                   atol=0, rtol=0, equal_nan=True)
        a, b = a.masked_fill(~finite, 0), b.masked_fill(~finite, 0)
        error += (a - b).square().sum()
        energy += (a.square() + b.square()).sum()
    if not error <= 1e-3 * energy:
        raise AssertionError("normalized squared error exceeds 1e-3")

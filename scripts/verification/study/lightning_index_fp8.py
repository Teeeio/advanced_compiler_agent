"""Lightning Indexer 的 E4M3FN 输入。计时包含逐值解码、可选反量化与完整掩码。"""
if __package__:
    from .lightning_index import OP, check
    from .fp8_bytes import decode
else:
    from lightning_index import OP, check
    from fp8_bytes import decode


CASES = {}
for label, s, kv, h, d, segment, scale in (
    ("ds-v32-decode-b1", 1, 16384, 64, 128, 16384, True),
    ("chunk-prefill", 8192, 32768, 32, 64, 512, False),
    ("chunk-prefill-kscale", 8192, 32768, 32, 64, 512, True),
    *((f"index-q{q}-ctx{n}", q, n, 64, 128, n, True)
      for n in (4096, 8192, 16384, 32768, 65536, 131072) for q in (2048, 4096)),
):
    # 设备每批不超过 2^27 个头分数。原始输入和输出均保留全尺寸。
    step = min(s, segment, (1 << 27) // (h * segment))
    CASES[label + "-float8_e4m3fn"] = dict(shape=[1, s, h, d], other_shape=[1, kv, 1, d],
        segment=segment, scale=scale, dtype="float8_e4m3fn", chunks=s // step, large=True, backend="torch")


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    _, s, h, _ = cfg["shape"]
    kv = cfg["other_shape"][1]
    rng = torch.Generator().manual_seed(seed)
    # 原 CallWorkload 依次生成 Q、K、权重和可选比例，随后用同一随机流重建 Q 与 K。
    for name in ("shape", "other_shape"):
        torch.randn(cfg[name], generator=rng)
    weights = torch.randn(s, h, generator=rng)
    if cfg["scale"]:
        torch.randn(1, kv, 1, generator=rng)
    q = torch.randn(cfg["shape"], generator=rng).to(torch.float8_e4m3fn)
    keys = torch.randn(cfg["other_shape"], generator=rng)
    if cfg["scale"]:
        scale = keys.abs().amax(-1).clamp_min(1e-4) / 448
        keys = keys / scale.unsqueeze(-1)
    k = keys.to(torch.float8_e4m3fn)
    pos = torch.arange(kv - s, kv, dtype=torch.int32)
    ks, ke = pos - pos % cfg["segment"], pos + 1
    args = q, k, weights, ks, ke
    ref = k[0, :, 0].float()
    if cfg["scale"]:
        args += (scale,)
        ref *= scale[0]

    # 原 FP32 头归约顺序，按清单窗口跳过整段不可见的键。
    out = torch.full((1, s, kv, 1), -torch.inf)
    x = q[0].float()
    step = min(64, (1 << 26) // (h * kv))
    for i in range(0, s, step):
        rows = slice(i, i + step)
        lo, hi = int(ks[i]), int(ke[min(i + step, s) - 1])
        col = torch.arange(lo, hi)
        valid = (col >= ks[rows, None]) & (col < ke[rows, None])
        scores = torch.einsum("shd,nd->hsn", x[rows], ref[lo:hi])
        logits = (scores.relu_() * weights[rows].T[..., None]).sum(0)
        out[0, rows, lo:hi, 0] = logits.masked_fill_(~valid, -torch.inf)
    return args, (out,)


def variants(case):
    return {"torch_fp8_index_sum": "设备端查表还原 E4M3FN，按头加权求和",
            "torch_fp8_index_bmm": "设备端按同一表还原，以批量矩阵乘归约各头"}


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, s, h, d = cfg["shape"]
    kv, segment = cfg["other_shape"][1], cfg["segment"]
    length, step = min(s, segment), s // cfg["chunks"]
    batch = s // length
    begin = kv - batch * segment

    def run(q, k, weights, ks, ke, scale=None):
        x = decode(q).reshape(batch, length, h, d)
        keys = decode(k)
        if scale is not None:
            keys *= scale.unsqueeze(-1)
        key = keys[0, begin:, 0].reshape(batch, segment, d).transpose(1, 2)
        gain = weights.view(batch, length, h)
        cols = torch.arange(begin, kv, dtype=torch.int32, device=q.device).view(batch, 1, segment)
        starts, ends = ks.view(batch, length, 1), ke.view(batch, length, 1)
        out = torch.full((batch, length, kv), -torch.inf, dtype=torch.float32, device=q.device)
        for i in range(0, length, step):
            rows = slice(i, i + step)
            scores = torch.bmm(x[:, rows].reshape(batch, step * h, d), key).relu_().view(-1, h, segment)
            w = gain[:, rows].reshape(-1, 1, h)
            if variant == "torch_fp8_index_sum":
                y = scores.mul_(w.transpose(1, 2)).sum(1)
            else:
                y = torch.bmm(w, scores)
            valid = (cols >= starts[:, rows]) & (cols < ends[:, rows])
            logits = y.view(batch, step, segment).masked_fill_(~valid, -torch.inf)
            for j in range(batch):
                lo = begin + j * segment
                out[j, rows, lo:lo + segment] = logits[j]
        return (out.view(1, s, kv, 1),)

    return run

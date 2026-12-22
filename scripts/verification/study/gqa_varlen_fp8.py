"""GQAVarlenFwdOp E4M3FN。保留右对齐因果窗口、空请求和每头 sink。"""
from itertools import accumulate

if __package__:
    from .fp8_bytes import decode
    from .gqa_varlen import variants
else:
    from fp8_bytes import decode
    from gqa_varlen import variants


OP = "GQAVarlenFwdOp"
CASES = {
    f"{label}-float8_e4m3fn": dict(
        shape=[sum(queries), h, 128], other_shape=[sum(keys), hk, 128],
        q_lens=queries, kv_lens=keys, window=window, sinks=sinks,
        dtype="float8_e4m3fn", out_dtype="bfloat16", backend="torch",
    )
    for label, h, hk, queries, keys, window, sinks in (
        ("llama-8b-fp8", 32, 8, [512]*4, [512]*4, -1, False),
        ("llama-70b-fp8-q-lt-kv", 64, 8, [512]*2, [1024, 2048], -1, False),
        ("qwen3-fp8-ragged", 32, 4, [1, 17, 1000, 0, 1999], [1, 17, 1000, 3000, 2128], -1, False),
        ("llama-8b-fp8-w256", 32, 8, [512]*4, [512]*4, 256, False),
        ("llama-8b-fp8-sink", 32, 8, [512]*4, [512]*4, -1, True),
    )
}


def draw(cfg, batch, seed):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    hkv = cfg["other_shape"][-2]
    q, k, v = ((torch.randn(cfg[key], generator=gen) * std).to(torch.float8_e4m3fn)
               for key, std in (("shape", 2.), ("other_shape", 2.), ("other_shape", .2)))
    scales = tuple(torch.rand(batch, hkv, generator=gen) * .5 + .75 for _ in range(3))
    return q, k, v, *scales


def reference(q, k, v, dtype, window=-1, sinks=None):
    """按原参考展开各查询头的 K/V，完整保留每个请求的键轴。"""
    import torch

    n, h, d = q.shape
    length, hk, _ = k.shape
    groups = h // hk
    qpos = torch.arange(n)[:, None] + length - n
    kpos = torch.arange(length)
    hidden = kpos > qpos
    if window >= 0:
        hidden |= kpos < qpos - window
    key, value = (t.repeat_interleave(groups, dim=1).transpose(0, 1).float() for t in (k, v))
    scores = (q.transpose(0, 1).float() @ key.transpose(1, 2)) * d**-0.5
    scores.masked_fill_(hidden, -torch.inf)
    if sinks is not None:
        scores = torch.cat((scores, sinks[:, None, None].expand(-1, n, 1)), -1)
    prob = scores.softmax(-1)[..., :length]
    return (prob @ value).transpose(0, 1).to(dtype).contiguous()


def attend(q, k, v, qpos, variant, dtype, window=-1, sinks=None):
    """按 KV 头合并各组查询。每块不超过 2^24 个 FP32 分数。"""
    import torch

    n, h, d = q.shape
    length, hk, _ = k.shape
    kpos = torch.arange(length, device=q.device, dtype=torch.int32)
    step = (1 << 24) // (h * length)
    parts = []
    for start in range(0, n, step):
        rows = slice(start, start + step)
        count = min(step, n - start)
        query = q[rows].transpose(0, 1).reshape(hk, -1, d)
        logits = torch.bmm(query, k.permute(1, 2, 0)).mul_(d**-0.5).view(h, count, length)
        hidden = kpos > qpos[rows, None]
        if window >= 0:
            hidden |= kpos < qpos[rows, None] - window
        logits.masked_fill_(hidden, -torch.inf)
        if sinks is not None:
            logits = torch.cat((logits, sinks[:, None, None].expand(-1, count, 1)), -1)
        if variant == "torch_softmax":
            weights = logits.softmax(-1)
        else:
            weights = (logits - logits.amax(-1, keepdim=True)).exp()
        p = weights[..., :length].reshape(hk, -1, length)
        result = torch.bmm(p, v.transpose(0, 1)).view(h, count, d)
        if variant == "torch_late_div":
            result = result / weights.sum(-1, keepdim=True)
        parts.append(result.transpose(0, 1).to(dtype))
    return torch.cat(parts)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    q, k, v, sq, sk, sv = draw(cfg, len(cfg["q_lens"]), seed)
    cu_q, cu_k = (torch.tensor(list(accumulate(cfg[name], initial=0)), dtype=torch.int32)
                  for name in ("q_lens", "kv_lens"))
    args = q, k, v, cu_q, cu_k, sq, sk, sv
    h = q.shape[1]
    group = h // k.shape[1]
    sinks = None
    if cfg["sinks"]:
        sinks = torch.linspace(-2, 10, h)
        args += (sinks,)
    out = torch.empty(q.shape, dtype=torch.bfloat16)
    rejected = False
    for i, n in enumerate(cfg["q_lens"]):
        if n == 0:
            continue
        qs, ks = slice(cu_q[i], cu_q[i + 1]), slice(cu_k[i], cu_k[i + 1])
        # 原 ScaledWorkload 在反量化后先舍入到输出精度，再用 FP32 打分。
        x = (q[qs].float() * sq[i].repeat_interleave(group)[:, None]).bfloat16()
        key = (k[ks].float() * sk[i, :, None]).bfloat16()
        value = (v[ks].float() * sv[i, :, None]).bfloat16()
        out[qs] = reference(x, key, value, out.dtype, cfg["window"], sinks)
        if not rejected and n > 1:
            zero = reference(torch.zeros_like(x), key, value, out.dtype, cfg["window"], sinks)
            rejected = not torch.allclose(zero, out[qs], atol=.08, rtol=.02)
    if not rejected:
        raise AssertionError("query-zeroed control was accepted")
    return args, out


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    groups = cfg["shape"][1] // cfg["other_shape"][1]

    def run(q, k, v, cu_q, cu_k, sq, sk, sv, sinks=None):
        outputs = []
        q, k, v = (decode(t) for t in (q, k, v))
        for i, (n, length) in enumerate(zip(cfg["q_lens"], cfg["kv_lens"])):
            if not n:
                continue
            qids = cu_q[i:i + 1] + torch.arange(n, device=q.device, dtype=torch.int32)
            kids = cu_k[i:i + 1] + torch.arange(length, device=q.device, dtype=torch.int32)
            pos = cu_k[i + 1:i + 2] - cu_k[i:i + 1] + qids - cu_q[i + 1:i + 2]
            x = q.index_select(0, qids) * sq[i].repeat_interleave(groups)[:, None]
            key = k.index_select(0, kids) * sk[i, :, None]
            value = v.index_select(0, kids) * sv[i, :, None]
            x, key, value = (t.bfloat16().float() for t in (x, key, value))
            outputs.append(attend(x, key, value, pos, variant, torch.bfloat16, cfg["window"], sinks))
        return torch.cat(outputs)

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=.08, rtol=.02, equal_nan=True)

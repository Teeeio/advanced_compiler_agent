"""GQAVarlenFwdOp 其余 20 个 16 位规格。长窗口、Gemma、旋转位置编码和注意力 sink。"""
from itertools import accumulate

if __package__:
    from .gqa_varlen import OP, check, variants
else:
    from gqa_varlen import OP, check, variants


CASES = {
    f"{label}-{dtype}": dict(
        shape=[sum(queries), h, d], other_shape=[sum(keys), hk, d], dtype=dtype, backend="torch",
        q_lengths=queries, kv_lengths=keys, window=window, rotary_dim=width, layout=layout, sinks=sinks,
    )
    for label, h, hk, d, queries, keys, window, width, layout, sinks in (
        ("llama-8b-long-w1024", 32, 8, 128, [2048] * 4, [2048] * 4, 1024, 0, None, False),
        ("llama-70b-long-w1024", 64, 8, 128, [2048] * 4, [2048] * 4, 1024, 0, None, False),
        ("gemma4-31b-uniform", 32, 4, 512, [2048] * 2, [2048] * 2, -1, 0, None, False),
        ("gemma4-31b-q-lt-kv", 32, 4, 512, [512] * 2, [1024, 2048], -1, 0, None, False),
        ("gemma4-26b-a4b-ragged", 16, 2, 512, [1000, 2048, 3000], [1000, 2048, 3000], -1, 0, None, False),
        ("llama-8b-uniform-rope", 32, 8, 128, [512] * 4, [512] * 4, -1, 128, "neox", False),
        ("gpt-oss-rope-interleaved", 64, 8, 64, [512] * 4, [512] * 4, -1, 64, "interleaved", False),
        ("llama-8b-rope-partial", 32, 8, 128, [1, 0, 1000, 17], [1024, 0, 1000, 17], -1, 64, "neox", False),
        ("qwen-ragged-rope", 16, 2, 128, [3000, 1, 17], [3000, 1000, 17], -1, 128, "interleaved", False),
        ("gpt-oss-sink-mixed", 64, 8, 64, [1024, 1, 0, 17], [1024, 1025, 0, 17], 128, 0, None, True),
    )
    for dtype in ("float16", "bfloat16")
}


def _rotate(x, positions, cos, sin, layout):
    import torch

    width = cos.shape[1] * 2
    c, s = (table.index_select(0, positions)[:, None].float() for table in (cos, sin))
    front = x[..., :width].float()
    if layout == "neox":
        a, b = front.chunk(2, dim=-1)
        rotated = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
    else:
        a, b = front[..., ::2], front[..., 1::2]
        rotated = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    # apply_dense_rope 在算分前舍入至输入精度。部分旋转只操作前 width 列。
    rotated = rotated.to(x.dtype)
    return rotated if width == x.shape[-1] else torch.cat((rotated, x[..., width:]), dim=-1)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    _, heads, d = cfg["shape"]
    hk = cfg["other_shape"][1]
    groups = heads // hk
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(cfg[name], dtype=dtype, generator=gen, device="cpu")
               for name in ("shape", "other_shape", "other_shape"))
    cu_q, cu_k = (torch.tensor(list(accumulate(cfg[name], initial=0)), dtype=torch.int32)
                  for name in ("q_lengths", "kv_lengths"))
    args = q, k, v, cu_q, cu_k
    if cfg["rotary_dim"]:
        angles = torch.rand(max(cfg["kv_lengths"]), cfg["rotary_dim"] // 2, generator=gen) * (2 * torch.pi)
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
        args += cos, sin
    if cfg["sinks"]:
        sinks = torch.linspace(-2, 10, heads, dtype=torch.float32)
        args += (sinks,)

    # 与 GQAVarlenFwdWorkload 相同，每次只展开一个 KV 头对应的查询头。
    expected = torch.empty_like(q)
    tol = 1e-3 if dtype == torch.float16 else 1e-2
    rejected = False
    for i, (nq, nk) in enumerate(zip(cfg["q_lengths"], cfg["kv_lengths"])):
        if not nq:
            continue
        qs, ks = slice(int(cu_q[i]), int(cu_q[i + 1])), slice(int(cu_k[i]), int(cu_k[i + 1]))
        x, key = q[qs], k[ks]
        pos = torch.arange(nk)
        query_pos = pos[nk - nq:]
        if cfg["rotary_dim"]:
            x = _rotate(x, query_pos, cos, sin, cfg["layout"])
            key = _rotate(key, pos, cos, sin, cfg["layout"])
        hidden = pos > query_pos[:, None]
        if cfg["window"] >= 0:
            hidden |= pos < query_pos[:, None] - cfg["window"]
        for j in range(hk):
            span = slice(j * groups, (j + 1) * groups)
            keys = key[:, j].float().T.expand(groups, d, nk)
            value = v[ks, j].float().expand(groups, nk, d)
            scores = (x[:, span].transpose(0, 1).float() @ keys) * d**-0.5
            if cfg["sinks"]:
                scores = torch.cat((scores, sinks[span, None, None].expand(-1, nq, 1)), dim=-1)
            scores[..., :nk].masked_fill_(hidden, -torch.inf)
            expected[qs, span] = (scores.softmax(-1)[..., :nk] @ value).transpose(0, 1)
            # 原 query-zeroed 负对照。一组已超出容差即可排除整个零查询输出。
            if not rejected:
                scores[..., :nk].zero_().masked_fill_(hidden, -torch.inf)
                zeroed = (scores.softmax(-1)[..., :nk] @ value).transpose(0, 1).to(dtype)
                rejected = not torch.allclose(zeroed, expected[qs, span], atol=tol, rtol=tol)
    if not rejected:
        raise AssertionError("query-zeroed control was accepted")
    return args, expected


def build(case, variant):
    import torch

    cfg = CASES[case]
    _, h, d = cfg["shape"]
    hk = cfg["other_shape"][1]
    groups = h // hk

    def run(q, k, v, cu_q, cu_k, *extra):
        parts = []
        for i, (nq, nk) in enumerate(zip(cfg["q_lengths"], cfg["kv_lengths"])):
            if not nq:
                continue
            # 读取设备端两组位置。每段独立右对齐，空段前后的请求互不影响。
            q_ids = cu_q[i:i + 1] + torch.arange(nq, dtype=torch.int32, device=q.device)
            key_pos = torch.arange(nk, dtype=torch.int32, device=q.device)
            k_ids = cu_k[i:i + 1] + key_pos
            q_pos = cu_k[i + 1:i + 2] - cu_k[i:i + 1] - (cu_q[i + 1:i + 2] - q_ids)
            x = q.index_select(0, q_ids)
            key, val = (t.index_select(0, k_ids) for t in (k, v))
            if cfg["rotary_dim"]:
                x = _rotate(x, q_pos, *extra, cfg["layout"])
                key = _rotate(key, key_pos, *extra, cfg["layout"])
            x, key, val = (t.transpose(0, 1).float() for t in (x, key, val))
            # 每块至多 16M 个 FP32 注意力分数，每行保留完整 softmax 轴。
            step = min(nq, (1 << 24) // (h * nk))
            for start in range(0, nq, step):
                rows = slice(start, start + step)
                n = min(step, nq - start)
                query = x[:, rows].reshape(hk, groups * n, d)
                scores = torch.bmm(query, key.transpose(1, 2)).mul_(d**-0.5)
                hidden = key_pos > q_pos[rows, None]
                if cfg["window"] >= 0:
                    hidden |= key_pos < q_pos[rows, None] - cfg["window"]
                scores.view(h, n, nk).masked_fill_(hidden, -torch.inf)
                if cfg["sinks"]:
                    sink = extra[0].view(h, 1, 1).expand(-1, n, 1).reshape(hk, groups * n, 1)
                    scores = torch.cat((scores, sink), dim=-1)
                if variant == "torch_softmax":
                    y = torch.bmm(scores.softmax(-1)[..., :nk], val)
                else:
                    weights = (scores - scores.amax(-1, keepdim=True)).exp()
                    y = torch.bmm(weights[..., :nk], val) / weights.sum(-1, keepdim=True)
                parts.append(y.view(h, n, d).transpose(0, 1).to(q.dtype))
        return torch.cat(parts, dim=0)

    return run

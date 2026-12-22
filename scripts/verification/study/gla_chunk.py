"""GLAChunkFwdOp。每 64 个位置为一块，用仿射变换的并行前缀取各块初态及最终状态。"""

OP = "GLAChunkFwdOp"
CASES = {
    f"{length}k-{suffix}": dict(shape=[2, length * 1024, 4, 64], dtype=dtype, chunk_size=64, scale=0.125,
                                initial=length in (4, 16), backend="torch")
    for length in (2, 4, 8, 16)
    for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, k = cfg["shape"]
    size = cfg["chunk_size"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # GLAChunkwiseCall 先物化清单中的 g 和可选初态，再按同一随机流生成对数门值。
    q, key, v, raw = (torch.randn(b, s, h, k, generator=rng, device="cpu").to(dtype) for _ in range(4))
    initial = torch.randn(b, h, k, k, generator=rng, device="cpu") * 0.1 if cfg["initial"] else None
    gate = -torch.rand(raw.shape, generator=rng, device="cpu").to(dtype)
    args = (q * 0.1, key * 0.1, v * 0.1, gate)
    if initial is not None:
        args += (initial,)

    # workloads.linear_attention.gla.gla_fwd_chunked_torch。CPU 只按原始块推进。
    q = args[0].float() * cfg["scale"]
    key, v = args[1].float(), args[2].float()
    gates = gate.float().reshape(b, -1, size, h, k).cumsum(2).reshape(b, s, h, k)
    state = q.new_zeros((b, h, k, k)) if initial is None else initial
    mask = torch.ones(size, size, dtype=torch.float32, device="cpu").tril()
    chunks = []
    for start in range(0, s, size):
        pos = slice(start, start + size)
        g = gates[:, pos]
        qg = q[:, pos] * g.exp()
        history = torch.einsum("bthk,bhkv->bthv", qg, state)
        score = torch.einsum("bihk,bjhk->bhij", qg, key[:, pos] * (-g).exp()) * mask
        local = torch.einsum("bhij,bjhv->bihv", score, v[:, pos])
        chunks.append(history + local)
        adjusted = key[:, pos] * (g[:, -1:] - g).exp()
        state = state * g[:, -1].exp().unsqueeze(-1) + torch.einsum("bthk,bthv->bhkv", adjusted, v[:, pos])
    return args, (torch.cat(chunks, 1).to(dtype), state)


def variants(case):
    return {
        "torch_gla_doubling": "按块批量矩阵乘，每层将状态前缀覆盖范围加倍",
        "torch_gla_pairs": "相邻两块递归合并，回填偶数块，减少长序列重复读写",
    }


def _pairs(factors, values):
    """合并相邻的线性递推，奇数下标处先得到完整状态，再还原偶数下标处的状态。"""
    import torch

    m, count, k, v = values.shape
    if count == 1:
        return values
    a, b = factors.reshape(m, count // 2, 2, k, 1).unbind(2)
    x, y = values.reshape(m, count // 2, 2, k, v).unbind(2)
    odd = _pairs(a * b, x * b + y)
    even = x if count == 2 else torch.cat((x[:, :1], x[:, 1:] + odd[:, :-1] * a[:, 1:]), dim=1)
    return torch.stack((even, odd), dim=2).reshape(m, count, k, v)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, s, h, k = cfg["shape"]
    size = cfg["chunk_size"]
    count = s // size

    def run(q, key, v, gate, initial=None):
        qf, kf, vf, gf = (x.transpose(1, 2).reshape(-1, size, k).float() for x in (q, key, v, gate))
        g = gf.cumsum(1)
        qg = qf * cfg["scale"] * g.exp()
        score = torch.bmm(qg, (kf * (-g).exp()).transpose(1, 2)).tril()
        local = torch.bmm(score, vf)
        adjusted = kf * (g[:, -1:] - g).exp()
        updates = torch.bmm(adjusted.transpose(1, 2), vf).view(b * h, count, k, k)
        factors = g[:, -1].exp().view(b * h, count, k, 1)
        # 每块仿射递推 H' = factors * H + updates。先将初态并入第一块的常量项。
        if initial is None:
            first = qf.new_zeros((b * h, 1, k, k))
        else:
            first = initial.view(b * h, 1, k, k)
            updates = torch.cat((updates[:, :1] + factors[:, :1] * first, updates[:, 1:]), dim=1)
        if variant == "torch_gla_pairs":
            states = _pairs(factors, updates)
        else:
            states = updates
            distance = 1
            while distance < count:
                merged = states[:, distance:] + factors[:, distance:] * states[:, :-distance]
                states = torch.cat((states[:, :distance], merged), dim=1)
                factors = torch.cat((factors[:, :distance], factors[:, distance:] * factors[:, :-distance]), dim=1)
                distance *= 2
        prior = torch.cat((first, states[:, :-1]), dim=1).reshape(-1, k, k)
        out = (torch.bmm(qg, prior) + local).view(b, h, s, k)
        return out.transpose(1, 2).to(q.dtype).contiguous(), states[:, -1].reshape(b, h, k, k).contiguous()

    return run


def check(out, expected):
    import torch

    tol = 5e-2 if expected[0].dtype == torch.float16 else 1e-1
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)
    for actual, ref in zip(out, expected, strict=True):
        a, b = actual.float().flatten(), ref.float().flatten()
        if torch.count_nonzero(b):
            cosine = torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
            if not cosine > 0.99:
                raise AssertionError("GLA output or final state cosine must exceed 0.99")

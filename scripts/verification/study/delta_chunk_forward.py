"""DeltaNetChunkFwdOp。原 Partial 只核对 o，另按清单公式核对五个反向保存量。"""

OP = "DeltaNetChunkFwdOp"
CASES = {
    f"train-{n}k-{dtype}": dict(shape=[2, 4, 1024 * n, 64], dtype=dtype, chunk_size=64, backend="torch")
    for n in (2, 4, 8, 16) for dtype in ("float16", "bfloat16")
}
CASES["deltanet-1.3b-train-bfloat16"] = dict(shape=[1, 16, 256, 128], dtype="bfloat16",
                                             chunk_size=64, backend="torch")


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, h, length, d = cfg["shape"]
    dtype, size = getattr(torch, cfg["dtype"]), cfg["chunk_size"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # DeltaNetChunkwiseCall 先物化四个正态张量，再重采样 beta。
    q, k, v, raw = (torch.randn(shape, generator=rng).to(dtype)
                    for shape in [cfg["shape"]] * 3 + [(b, h, length)])
    args = (q * .1, k * .1, v * .1, torch.rand(raw.shape, generator=rng).to(dtype) * .5)

    # 对齐 deltanet_differentiable_fwd_torch 的 FP32 逐块求逆和串行状态更新。
    # 清单 linear_attention.yaml 规定 Aw = Au = A^-1，w、u 分别投影 beta*k、beta*v。
    # 保存量直接取自逐块计算，含第 0 个边界的全零状态。舍入仅用于返回值。
    q, k, v, beta = (x.float() for x in args)
    eye, mask = torch.eye(size), torch.ones(size, size).tril()
    states = [torch.zeros(b, h, d, d)]
    inverses, keys, values, outputs = [], [], [], []
    for start in range(0, length, size):
        pos = slice(start, start + size)
        qc, kc, vc, step = q[:, :, pos], k[:, :, pos], v[:, :, pos], beta[:, :, pos, None]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        inv = torch.linalg.inv(eye + (step * gram).tril(-1))
        w, u = inv @ (kc * step), inv @ (vc * step)
        delta = u - w @ states[-1]
        outputs.append(qc @ states[-1] + ((qc @ kc.transpose(-2, -1)) * mask) @ delta)
        states.append(states[-1] + kc.transpose(-2, -1) @ delta)
        inverses.append(inv)
        keys.append(w)
        values.append(u)
    o, a, w, u = (torch.cat(parts, dim=2).to(dtype) for parts in (outputs, inverses, keys, values))
    return args, (o, torch.stack(states, dim=2), a, a, w, u)


def variants(case):
    return {
        "torch_delta_split": "分别投影校正键和值，按仿射前缀并行计算块边界状态",
        "torch_delta_join": "合并键和值做一次投影，再切分并计算相同的仿射前缀",
    }


def build(case, variant):
    import torch

    cfg = CASES[case]
    b, h, length, d = cfg["shape"]
    size = cfg["chunk_size"]
    count = length // size

    def run(q, k, v, beta):
        query, key, value = (x.reshape(-1, size, d).float() for x in (q, k, v))
        step = beta.reshape(-1, size, 1).float()
        kt = key.transpose(1, 2)
        # 沿用 delta_chunk_bwd 的有限级数。严格下三角 N 满足 N^64 = 0。
        power = -(step * torch.bmm(key, kt)).tril(-1)
        inv = torch.eye(size, device=q.device) + power
        for _ in range(5):
            power = torch.bmm(power, power)
            inv = inv + torch.bmm(power, inv)
        if variant == "torch_delta_split":
            w = torch.bmm(inv, key * step)
            u = torch.bmm(inv, value * step)
        else:
            w, u = torch.bmm(inv, torch.cat((key, value), dim=-1) * step).chunk(2, dim=-1)

        # S' = (I - K^T W) S + K^T U。由相邻区间合并出每个前缀的仿射变换。
        factor = (torch.eye(d, device=q.device) - torch.bmm(kt, w)).view(b * h, count, d, d)
        state = torch.bmm(kt, u).view(b * h, count, d, d)
        distance = 1
        while distance < count:
            update = state[:, distance:] + factor[:, distance:] @ state[:, :-distance]
            product = factor[:, distance:] @ factor[:, :-distance]
            state = torch.cat((state[:, :distance], update), dim=1)
            factor = torch.cat((factor[:, :distance], product), dim=1)
            distance *= 2
        states = torch.cat((torch.zeros_like(state[:, :1]), state), dim=1)
        prior = states[:, :-1].reshape(-1, d, d)
        local = torch.bmm(query, kt).tril()
        out = torch.bmm(query, prior) + torch.bmm(local, u - torch.bmm(w, prior))
        a = inv.view(b, h, length, size).to(q.dtype)
        return (out.view_as(q).to(q.dtype), states.view(b, h, count + 1, d, d), a, a.clone(),
                w.reshape_as(k).to(q.dtype), u.reshape_as(v).to(q.dtype))

    return run


def check(out, expected):
    import torch

    # chunkwise_verification 的 Partial(1) 只给主输出规定了容差。
    tol = .02 if expected[0].dtype == torch.float16 else .05
    torch.testing.assert_close(out[0], expected[0], atol=tol, rtol=tol, equal_nan=True)
    # 下列阈值仅用于本对照。FP32 边界状态允许前缀重排误差，其余按存储精度核对。
    for actual, ref in zip(out[1:], expected[1:], strict=True):
        limit = 1e-4 if ref.dtype == torch.float32 else torch.finfo(ref.dtype).eps
        torch.testing.assert_close(actual, ref, atol=limit, rtol=limit)

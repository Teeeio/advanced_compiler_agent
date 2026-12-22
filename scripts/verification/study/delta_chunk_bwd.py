"""DeltaNetChunkBwdOp。原始 CPU 分块求逆，对照 NPU 上的有限级数与仿射前缀。"""
OP = "DeltaNetChunkBwdOp"
CASES = {
    f"train-{n}k-{suffix}": dict(shape=[2, 4, 1024 * n, 64], dtype=dtype, backend="torch", chunk_size=64)
    for n in (2, 4, 8, 16) for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"))
}
CASES["deltanet-1.3b-train-bf16-128"] = dict(shape=[1, 16, 256, 128], dtype="bfloat16",
                                              backend="torch", chunk_size=64)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, h, s, d = cfg["shape"]
    size = cfg["chunk_size"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    # 清单生成 10 个输入，反向参考只使用前 5 个，按相同顺序消耗随机数。
    shapes = [(b, h, s, d)] * 4 + [(b, h, s), (b, h, s // size + 1, d, d),
                                  (b, h, s, size), (b, h, s, size), (b, h, s, d), (b, h, s, d)]
    args = [torch.randn(shape, generator=rng).to(torch.float32 if i == 5 else dtype) * 0.1
            for i, shape in enumerate(shapes)]
    args[4] = torch.rand(shapes[4], generator=rng).to(dtype) * 0.5
    leaves = [x.float().requires_grad_() for x in args[1:5]]
    q, k, v, beta = leaves
    state = torch.zeros(b, h, d, d)
    eye = torch.eye(size)
    mask = torch.ones(size, size).tril()
    outputs = []
    for start in range(0, s, size):
        pos = slice(start, start + size)
        qc, kc, vc, scale = q[:, :, pos], k[:, :, pos], v[:, :, pos], beta[:, :, pos, None]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        inv = torch.linalg.inv(eye + (scale * gram).tril(-1))
        delta = inv @ (vc * scale) - (inv @ (kc * scale)) @ state
        outputs.append(qc @ state + ((qc @ kc.transpose(-2, -1)) * mask) @ delta)
        state = state + kc.transpose(-2, -1) @ delta
    loss = (torch.cat(outputs, dim=2) * args[0].float()).sum()
    return tuple(args), tuple(x.to(dtype) for x in torch.autograd.grad(loss, leaves))


def variants(case):
    return {"torch_delta_split": "分开计算校正键和值", "torch_delta_join": "合并投影键和值后切分"}


def build(case, variant):
    import torch
    cfg = CASES[case]
    b, h, s, d = cfg["shape"]
    size = cfg["chunk_size"]
    count = s // size

    def run(do, q, k, v, beta, *_):
        leaves = [x.detach().float().requires_grad_() for x in (q, k, v, beta)]
        query, key, val = [x.reshape(-1, size, d) for x in leaves[:3]]
        scale = leaves[-1].reshape(-1, size, 1)
        kt = key.transpose(1, 2)
        # N 严格下三角且块长 64，N^64=0。六次倍增即为完整的单位下三角逆。
        power = -(scale * torch.bmm(key, kt)).tril(-1)
        inv = torch.eye(size, device=q.device) + power
        for _ in range(5):
            power = torch.bmm(power, power)
            inv = inv + torch.bmm(power, inv)
        if variant == "torch_delta_split":
            w = torch.bmm(inv, key * scale)
            u = torch.bmm(inv, val * scale)
        else:
            w, u = torch.bmm(inv, torch.cat((key, val), dim=-1) * scale).chunk(2, dim=-1)

        # 块间递推为 S'=(I-K^T W) S + K^T U。按序组成每个块的仿射前缀。
        factor = (torch.eye(d, device=q.device) - torch.bmm(kt, w)).view(b * h, count, d, d)
        state = torch.bmm(kt, u).view(b * h, count, d, d)
        distance = 1
        while distance < count:
            update = state[:, distance:] + factor[:, distance:] @ state[:, :-distance]
            state = torch.cat((state[:, :distance], update), dim=1)
            factor = torch.cat((factor[:, :distance], factor[:, distance:] @ factor[:, :-distance]), dim=1)
            distance *= 2
        prior = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), dim=1).reshape(-1, d, d)
        local = torch.bmm(query, kt).tril()
        out = torch.bmm(query, prior) + torch.bmm(local, u - torch.bmm(w, prior))
        grads = torch.autograd.grad(out.reshape_as(q), leaves, do.float())
        return tuple(x.to(q.dtype) for x in grads)

    return run


def check(out, expected):
    import torch
    tol = 0.005 if expected[0].dtype == torch.float16 else 0.02
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

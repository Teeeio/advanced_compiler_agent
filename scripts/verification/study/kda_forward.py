"""KDAFwdOp 的八个单步规格。保留逐键通道的对数门、L2 归一化和 FP32 初末态。"""

OP = "KDAFwdOp"
CASES = {
    f"kda-tp{tp}-decode-b{b}-bfloat16": dict(shape=[b, 1, 32 // tp, 128], dtype="bfloat16",
                                             backend="torch")
    for tp, b in ((1, 1), (1, 64), (1, 8), (1, 32), (1, 128), (1, 256), (8, 32), (8, 256))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, _, h, k = cfg["shape"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # KDAFwdCall 先物化 q/k/v/g/beta/initial_state，再依次替换 g 与 beta。
    q, key, v, raw_g = (torch.randn(cfg["shape"], generator=rng, device="cpu").bfloat16() for _ in range(4))
    raw_step = torch.randn(b, 1, h, generator=rng, device="cpu")
    state = torch.randn(b, h, k, k, generator=rng, device="cpu") * 0.01
    g = torch.nn.functional.logsigmoid(torch.rand(raw_g.shape, generator=rng, device="cpu")).bfloat16()
    beta = torch.rand(raw_step.shape, generator=rng, device="cpu").bfloat16() * 0.5
    args = (q * 0.1, key * 0.1, v * 0.1, g, beta, state)

    # kda_ref 的 chunk=1 分支。严格下三角全零，单位三角系统的解等于右端项。
    # 沿独立批次限制 FP64 临时量，保留每个头的完整 128×128 状态。
    final = torch.empty_like(state)
    out = torch.empty_like(v)
    for start in range(0, b, 8):
        part = slice(start, start + 8)
        query, key, value, gate, step = (x[part].transpose(1, 2).double() for x in args[:5])
        query = query * (query.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * k**-0.5
        key = key * (key.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        memory = state[part].double()
        decay = gate.exp()
        written = step.unsqueeze(-1) * (value - (key * decay) @ memory)
        attention = query @ key.transpose(-1, -2)
        out[part] = ((query * decay) @ memory + attention @ written).transpose(1, 2)
        final[part] = decay.transpose(-1, -2) * memory + key.transpose(-1, -2) @ written
    return args, (out, final)


def variants(case):
    return {
        "torch_kda_sum": "逐通道衰减后，在键轴作 FP32 逐元素乘加和归约",
        "torch_kda_bmm": "合并批次与头，使用两次 FP32 批量矩阵乘法读取和投影状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    b, _, h, k = CASES[case]["shape"]

    def read(vec, state):
        if variant == "torch_kda_sum":
            return (vec.unsqueeze(-1) * state).sum(-2)
        return torch.bmm(vec.reshape(-1, 1, k), state.view(-1, k, k)).view(b, h, k)

    def run(q, key, value, g, beta, state):
        query, key = q[:, 0].float(), key[:, 0].float()
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6) * k**-0.5
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        retained = state * g[:, 0].float().exp().unsqueeze(-1)
        delta = beta[:, 0].float().unsqueeze(-1) * (value[:, 0].float() - read(key, retained))
        updated = retained + key.unsqueeze(-1) * delta.unsqueeze(-2)
        return read(query, updated)[:, None].to(value.dtype), updated

    return run


def check(out, expected):
    import torch

    # kda_verification 对两个张量分别要求逐点精度和总误差能量比，避免零张量蒙混过关。
    tol = 1.6e-2
    for value, ref in zip(out, expected, strict=True):
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise AssertionError("KDA shape or dtype mismatch")
        error = torch.zeros((), dtype=torch.float64)
        energy = torch.zeros((), dtype=torch.float64)
        blocks = zip(value.reshape(-1).split(1 << 20), ref.reshape(-1).split(1 << 20), strict=True)
        for x, y in blocks:
            torch.testing.assert_close(x, y, atol=tol, rtol=tol)
            a, b = x.double(), y.double()
            error += (a - b).square().sum()
            energy += a.square().sum() + b.square().sum()
        if not error <= 1e-3 * energy:
            raise AssertionError("KDA normalized error exceeds 1e-3")

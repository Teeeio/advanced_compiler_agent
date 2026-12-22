"""KDAFwdOp 长序列。原始 16 步 FP64 参考和两种 FP32 合批宽度。"""

OP = "KDAFwdOp"
CASES = {}
PACKED = {}
LARGE = {}
XL = {}
for length in (4096, 16384, 65536):
    for tp in (8, 4, 2, 1):
        large = length == 65536 and tp != 8
        group = LARGE if large else CASES
        group[f"kda-tp{tp}-{length}-bfloat16"] = dict(
            shape=[1, length, 32 // tp, 128], dtype="bfloat16", backend="torch", large=large)
CASES["kda-tp1-raw-gate-4096-bfloat16"] = dict(
    shape=[1, 4096, 32, 128], dtype="bfloat16", backend="torch", raw_gate=True)
for group, tp, label, lengths, dtype in (
    (PACKED, 8, "1024-7168", [1024, 7168], "bfloat16"),
    (PACKED, 1, "4x1024", [1024] * 4, "bfloat16"),
    (PACKED, 1, "4x1024", [1024] * 4, "float16"),
    (PACKED, 1, "1024-7168", [1024, 7168], "bfloat16"),
    (PACKED, 8, "16x8192", [8192] * 16, "bfloat16"),
    (LARGE, 1, "4x8192", [8192] * 4, "bfloat16"),
    (XL, 1, "16x8192", [8192] * 16, "bfloat16"),
):
    group[f"kda-tp{tp}-{label}-{dtype}"] = dict(
        shape=[1, sum(lengths), 32 // tp, 128], dtype=dtype, backend="torch", large=group is not PACKED,
        lengths=lengths, cpu_offsets=label != "4x8192")
ALL_CASES = CASES | PACKED | LARGE | XL


def inputs(case, seed):
    import torch

    cfg = ALL_CASES[case]
    shape = cfg["shape"]
    _, length, heads, d = shape
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # KDAFwdCall 先按签名物化五个浮点输入，raw gate 还会先物化 A_log、dt_bias。
    q, k, v, g = (torch.randn(shape, generator=rng).to(dtype) for _ in range(4))
    beta = torch.randn(shape[:3], generator=rng).to(dtype)
    extras = ()
    bounds = [0, length]
    if cfg.get("raw_gate"):
        rate = torch.randn(heads, generator=rng)
        bias = torch.randn(heads * d, generator=rng)
        extras = rate.uniform_(1., 16., generator=rng).log(), bias.normal_(generator=rng) * .1
    else:
        g = torch.nn.functional.logsigmoid(torch.rand(shape, generator=rng)).to(dtype)
        if "lengths" in cfg:
            offsets = torch.tensor([0, *cfg["lengths"]], dtype=torch.int64).cumsum(0)
            extras = (offsets, offsets.clone()) if cfg["cpu_offsets"] else (offsets,)
            bounds = extras[-1].tolist()
    beta = torch.rand(beta.shape, generator=rng).to(dtype) * .5
    args = q.mul_(.1), k.mul_(.1), v.mul_(.1), g, beta, *extras

    # kda_ref。序列互相独立，全为整块。按段计算以限制 FP64 逐通道权重的峰值。
    size = 16
    lower = torch.ones(size, size, dtype=torch.bool).tril()
    strict = lower.tril(-1)
    out = torch.empty_like(v)
    final = torch.empty(len(bounds) - 1, heads, d, d, dtype=torch.float32)
    if cfg.get("raw_gate"):
        rate = extras[0].double().exp()[:, None]
        bias = extras[1].double().view(heads, d)
    for i, (first, last) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        state = torch.zeros(1, heads, d, d, dtype=torch.float64)
        for start in range(first, last, size):
            pos = slice(start, start + size)
            query, key, value, gate, step = (x[:, pos].double() for x in args[:5])
            if cfg.get("raw_gate"):
                gate = -rate * torch.nn.functional.softplus(gate + bias)
            query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
            key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
            query = (query * d**-.5).transpose(1, 2)
            key, value, step = (x.transpose(1, 2) for x in (key, value, step))
            log = gate.transpose(1, 2).cumsum(2)
            gap = log.unsqueeze(-2) - log.unsqueeze(-3)
            weight = gap.masked_fill(~lower[..., None], -torch.inf).exp()
            system = step[..., None] * torch.einsum("nhic,nhijc,nhjc->nhij", key, weight, key)
            decay = log.exp()
            rhs = step[..., None] * (value - (key * decay) @ state)
            written = torch.linalg.solve_triangular(system.masked_fill(~strict, 0.), rhs,
                                                    upper=False, unitriangular=True)
            attention = torch.einsum("nhic,nhijc,nhjc->nhij", query, weight, key)
            out[:, pos] = ((query * decay) @ state + attention @ written).transpose(1, 2)
            carry = (log[..., -1:, :] - log).exp()
            state = decay[..., -1, :, None] * state + (key * carry).transpose(-1, -2) @ written
        final[i] = state[0]
    # query-zeroed 只消去两项输出投影，末态不变。非零输出被清空时归一误差必为 1。
    if not torch.count_nonzero(out):
        raise AssertionError("KDA query-zeroed control was accepted")
    return args, (out, final)


def variants(case):
    return {
        "torch_kda_batch8": "每次合批 8 个块求解，块间按序传递逐通道衰减后的 FP32 状态",
        "torch_kda_batch32": "每次合批 32 个块求解，块间按序传递逐通道衰减后的 FP32 状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = ALL_CASES[case]
    _, total, heads, d = cfg["shape"]
    raw = cfg.get("raw_gate", False)
    size = 16 if raw else 64
    window = size * (8 if variant == "torch_kda_batch8" else 32)

    def run(q, k, v, g, beta, *extras):
        bounds = [0, total]
        if raw:
            rate = extras[0].exp().view(1, 1, heads, 1)
            bias = extras[1].view(heads, d)
        elif extras:
            # 4x8192 只有设备 offsets。其余打包用例保留独立的 CPU offsets。
            bounds = extras[-1].cpu().tolist()
        out = torch.empty_like(v)
        final = []
        eye = torch.eye(size, device=q.device, dtype=torch.float32)
        i = 0
        while i < len(bounds) - 1:
            length = bounds[i + 1] - bounds[i]
            # 一次最多处理 4 条相邻等长序列。不同长度分开，互不填充或共享状态。
            n = 1
            while n < 4 and i + n + 1 < len(bounds) and bounds[i + n + 1] - bounds[i + n] == length:
                n += 1
            data = q, k, v, g, beta[..., None]
            if "lengths" in cfg:
                ids = extras[0][i:i+n, None] + torch.arange(length, device=q.device)
                data = tuple(x[0].index_select(0, ids.flatten()).view(n, length, heads, -1) for x in data)
            state = torch.zeros(n * heads, d, d, dtype=torch.float32, device=q.device)
            dst = out[:, bounds[i]:bounds[i + n]].view(n, length, heads, d)
            for start in range(0, length, window):
                pos = slice(start, start + window)
                count = min(window, length - start) // size
                blocks = []
                for field, x in enumerate(data):
                    part = x[:, pos].float()
                    if raw and field == 3:
                        part = -rate * torch.nn.functional.softplus(part + bias)
                    part = part.view(n, count, size, heads, -1).permute(1, 0, 3, 2, 4)
                    blocks.append(part.reshape(-1, size, x.shape[-1]))
                query, key, value, gate, step = blocks
                query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6) * d**-.5
                key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
                log = gate.cumsum(1)
                decay = log.exp()
                if raw:
                    # 原始门不受 logsigmoid([0,1]) 限制。只计算非正间隙，避免正指数溢出。
                    gap = log.unsqueeze(2) - log.unsqueeze(1)
                    weighted = gap.clamp_max(0).exp() * key[:, None]
                    gram = (key[:, :, None] * weighted).sum(-1)
                    attention = (query[:, :, None] * weighted).sum(-1).tril()
                else:
                    # 预计算门在 [-0.695, 0]，以块中心为原点，两个指数的自变量绝对值均小于 23。
                    centered = log - log[:, size // 2:size // 2 + 1]
                    left = centered.exp()
                    right = (key * (-centered).exp()).transpose(1, 2)
                    gram = torch.bmm(key * left, right)
                    attention = torch.bmm(query * left, right).tril()
                # 严格下三角 P 的 size 次幂为零。倍增得到完整逆，无截断近似。
                power = -(step * gram).tril(-1)
                inv = eye + power
                for _ in range(size.bit_length() - 2):
                    power = torch.bmm(power, power)
                    inv = inv + torch.bmm(power, inv)
                w, u = torch.bmm(inv, step * torch.cat((key * decay, value), -1)).chunk(2, -1)
                carry = key * (log[:, -1:] - log).exp()
                priors, writes = [], []
                for j in range(count):
                    part = slice(j * n * heads, (j + 1) * n * heads)
                    written = u[part] - torch.bmm(w[part], state)
                    priors.append(state)
                    writes.append(written)
                    state = (decay[part, -1, :, None] * state
                             + torch.bmm(carry[part].transpose(1, 2), written))
                y = torch.bmm(query * decay, torch.cat(priors)) + torch.bmm(attention, torch.cat(writes))
                dst[:, pos] = y.view(count, n, heads, size, d).permute(1, 0, 3, 2, 4).reshape(n, -1, heads, d)
            final.append(state.view(n, heads, d, d))
            i += n
        return out, torch.cat(final)

    return run


def check(out, expected):
    import torch

    # kda_verification 由查询精度决定两项容差，并逐张量核对归一误差。
    tol = 2e-3 if expected[0].dtype == torch.float16 else 1.6e-2
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape or actual.dtype != ref.dtype:
            raise AssertionError("KDA shape or dtype mismatch")
        error = torch.zeros((), dtype=torch.float64)
        energy = torch.zeros_like(error)
        for a, b in zip(actual.reshape(-1).split(1 << 20), ref.reshape(-1).split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, atol=tol, rtol=tol, equal_nan=True)
            a, b = a.double(), b.double()
            finite = torch.isfinite(a)
            a, b = a.masked_fill(~finite, 0), b.masked_fill(~finite, 0)
            error += (a - b).square().sum()
            energy += (a * a + b * b).sum()
        if not error <= 1e-3 * energy:
            raise AssertionError("KDA normalized squared error exceeds 1e-3")

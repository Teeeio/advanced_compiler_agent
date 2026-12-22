"""GDNFwdOp 长序列。CPU 用原 FP64 三角解，设备端比较两种 FP32 合批宽度。"""

OP = "GDNFwdOp"
# 只在 packed 规格中追加设备 offsets 和 CPU offsets。七项均省略初态。
CPU_INPUTS = (6,)
CASES = {
    f"{label}-{dtype}": dict(shape=[1, length, heads, 128], value_heads=hv, sequences=n,
                              chunk_size=64, dtype=dtype, backend="torch")
    for label, length, heads, hv, n, dtype in (
        ("q35-397b-tp8-2048", 2048, 2, 8, 1, "float16"),
        ("q35-397b-tp8-8192", 8192, 2, 8, 1, "float16"),
        ("prefill-4k", 4096, 16, 16, 1, "float16"),
        ("prefill-12k", 12288, 16, 16, 1, "float16"),
        ("prefill-32k", 32768, 16, 16, 1, "float16"),
        ("varlen-4x1k", 4096, 16, 16, 4, "bfloat16"),
        ("q35-397b-tp8-4x2048", 8192, 2, 8, 4, "float16"),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, total, heads, d = cfg["shape"]
    hv, n, size = cfg["value_heads"], cfg["sequences"], cfg["chunk_size"]
    dtype = getattr(torch, cfg["dtype"])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # GDNFwdCall 先按签名物化五个正态张量，再重采样对数门和步长。
    q, k, v, raw_g, raw_beta = (torch.randn(shape, generator=rng).to(dtype)
                                for shape in (cfg["shape"], cfg["shape"], (b, total, hv, d),
                                              (b, total, hv), (b, total, hv)))
    args = (q.mul_(.1), k.mul_(.1), v.mul_(.1), -torch.rand(raw_g.shape, generator=rng).to(dtype),
            torch.rand(raw_beta.shape, generator=rng).to(dtype) * .5)
    if n > 1:
        offsets = torch.arange(0, total + 1, total // n, dtype=torch.int64)
        args += (offsets, offsets.clone())

    # gdn_ref 的 FP64 长序列分支。七项均整块、无填充，packed 各段等长且初态独立。
    length = total if n == 1 else int(args[6][1])
    q, k, v, g, beta = (x.view(n, length, *x.shape[2:]) for x in args[:5])
    state = torch.zeros(n, hv, d, d, dtype=torch.float64)
    out = torch.empty_like(v)
    lower = torch.ones(size, size, dtype=torch.bool).tril()
    strict = lower.tril(-1)
    for start in range(0, length, size):
        pos = slice(start, start + size)
        query, key = (x[:, pos].double().repeat_interleave(hv // heads, 2).transpose(1, 2)
                      for x in (q, k))
        query = query * d**-.5
        value = v[:, pos].double().transpose(1, 2)
        log = g[:, pos].double().transpose(1, 2).cumsum(-1)
        step = beta[:, pos].double().transpose(1, 2).unsqueeze(-1)
        gap = log.unsqueeze(-1) - log.unsqueeze(-2)
        kt = key.transpose(-1, -2)
        system = step * gap.masked_fill(~strict, -torch.inf).exp() * (key @ kt)
        decay = log.exp().unsqueeze(-1)
        rhs = step * (value - decay * (key @ state))
        written = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        attention = gap.masked_fill(~lower, -torch.inf).exp() * (query @ kt)
        out[:, pos] = (decay * (query @ state) + attention @ written).transpose(1, 2)
        carry = (log[..., -1:] - log).exp().unsqueeze(-1)
        state = decay[..., -1:, :] * state + (key * carry).transpose(-1, -2) @ written
    return args, (out.view_as(args[2]), state.float())


def variants(case):
    return {
        "torch_gdn_batch8": "每次合并 8 个 64 步块求解，块间按序传递 FP32 状态",
        "torch_gdn_batch32": "每次合并 32 个 64 步块求解，块间按序传递 FP32 状态",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, total, heads, d = cfg["shape"]
    hv, size = cfg["value_heads"], cfg["chunk_size"]
    window = size * (8 if variant == "torch_gdn_batch8" else 32)

    def run(q, k, v, g, beta, cu_seqlens=None, cu_seqlens_cpu=None):
        data = q, k, v, g[..., None], beta[..., None]
        if cu_seqlens_cpu is not None:
            # 仅覆盖清单的等长打包。CPU 边界确定段长，设备边界用于逐段取 token。
            bounds = cu_seqlens_cpu.tolist()
            length = bounds[1]
            if bounds != list(range(0, total + 1, length)) or bounds[-1] != total:
                raise ValueError("GDN study requires equal-length packed sequences")
            ids = cu_seqlens[:-1, None] + torch.arange(length, device=q.device)
            data = tuple(x[0].index_select(0, ids.flatten()).view(*ids.shape, *x.shape[2:])
                         for x in data)
        n, length = data[0].shape[:2]
        state = torch.zeros(n * hv, d, d, device=q.device, dtype=torch.float32)
        eye = torch.eye(size, device=q.device, dtype=torch.float32)
        out = torch.empty_like(data[2])
        for start in range(0, length, window):
            pos = slice(start, start + window)
            count = min(window, length - start) // size
            # [块, 序列, 值头, 位置, 通道]，窗口内所有块一次并行求解。
            blocks = []
            for x in data:
                part = x[:, pos].reshape(n, count, size, *x.shape[2:]).permute(1, 0, 3, 2, 4)
                if x.shape[2] != hv:
                    part = part.repeat_interleave(hv // heads, 2)
                blocks.append(part.reshape(-1, size, x.shape[-1]).float())
            query, key, value, log, step = blocks
            query = query * d**-.5
            log = log.cumsum(1)
            decay = log.exp()
            weights = (log - log.transpose(1, 2)).tril().exp().tril()
            kt = key.transpose(1, 2)
            # 严格下三角 P 满足 P^64=0。逐级倍增得到完整 (I-P)^-1。
            power = -(step * weights * torch.bmm(key, kt)).tril(-1)
            inv = eye + power
            for _ in range(5):
                power = torch.bmm(power, power)
                inv = inv + torch.bmm(power, inv)
            w, u = torch.bmm(inv, step * torch.cat((decay * key, value), dim=-1)).chunk(2, -1)
            carry = key * (log[:, -1:] - log).exp()
            # written = u - w @ state。仅块间递推串行，输出投影合批计算。
            priors, writes = [], []
            for i in range(count):
                part = slice(i * n * hv, (i + 1) * n * hv)
                written = u[part] - torch.bmm(w[part], state)
                priors.append(state)
                writes.append(written)
                state = decay[part, -1:] * state + torch.bmm(carry[part].transpose(1, 2), written)
            attention = weights * torch.bmm(query, kt)
            y = decay * torch.bmm(query, torch.cat(priors)) + torch.bmm(attention, torch.cat(writes))
            out[:, pos] = y.view(count, n, hv, size, d).permute(1, 0, 3, 2, 4).reshape(n, -1, hv, d)
        return out.view_as(v), state.view(n, hv, d, d)

    return run


def check(out, expected):
    import torch

    # gated_verification 对输出与末态分别限制逐项误差和归一平方误差。
    tol = 1e-3 if expected[0].dtype == torch.float16 else 1.6e-2
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape or actual.dtype != ref.dtype:
            raise AssertionError("GDN shape or dtype mismatch")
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
            raise AssertionError("GDN normalized squared error exceeds 1e-3")

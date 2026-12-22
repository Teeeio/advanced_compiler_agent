"""DeltaNetFwdOp 框架候选。两项输出均按原 FLA 工作负载的规则验收。"""
if __package__:
    from . import delta_fla
else:
    import delta_fla


OP = delta_fla.OP
CPU_INPUTS = delta_fla.CPU_INPUTS
CASES = {name: dict(cfg, backend="torch") for name, cfg in delta_fla.CASES.items()}
check = delta_fla.check


def variants(case):
    if CASES[case]["shape"][1] == 1:
        return {
            "torch_delta_updated": "写入 FP32 新状态后沿键维度归约查询输出",
            "torch_delta_factored": "分别计算原状态与秩一增量的贡献，避免再次读取更新后的状态",
        }
    return {
        "torch_delta_separate": "64 步块内分别投影键和值，按仿射前缀计算各块起始状态",
        "torch_delta_combined": "64 步块内同次投影键和值，使用相同的仿射前缀",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, total, h, d = cfg["shape"]
    size = 64

    def prefill(query, key, value, step, initial):
        n, length = query.shape[:2]
        pad = -length % size
        count = (length + pad) // size

        def blocks(x):
            x = x.transpose(1, 2)
            if pad:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad))
            return x.reshape(-1, size, x.shape[-1])

        query, key, value, step = (blocks(x) for x in (query, key, value, step))
        kt = key.transpose(1, 2)
        # delta_chunk_forward 的严格下三角矩阵 P 满足 P^64=0。补齐的步长为零。
        power = -(step * torch.bmm(key, kt)).tril(-1)
        inv = torch.eye(size, device=query.device) + power
        for _ in range(5):
            power = torch.bmm(power, power)
            inv = inv + torch.bmm(power, inv)
        if variant == "torch_delta_separate":
            w = torch.bmm(inv, step * key)
            u = torch.bmm(inv, step * value)
        else:
            w, u = torch.bmm(inv, step * torch.cat((key, value), -1)).chunk(2, -1)

        # 每块以 S' = (I - K^T W) S + K^T U 更新状态。初态仅进入第一块。
        factor = (torch.eye(d, device=query.device) - torch.bmm(kt, w)).view(n * h, count, d, d)
        state = torch.bmm(kt, u).view(n * h, count, d, d)
        if initial is None:
            first = torch.zeros_like(state[:, :1])
        else:
            first = initial.reshape(n * h, 1, d, d)
            state = torch.cat((state[:, :1] + factor[:, :1] @ first, state[:, 1:]), 1)
        distance = 1
        while distance < count:
            updated = state[:, distance:] + factor[:, distance:] @ state[:, :-distance]
            state = torch.cat((state[:, :distance], updated), 1)
            if distance * 2 < count:
                product = factor[:, distance:] @ factor[:, :-distance]
                factor = torch.cat((factor[:, :distance], product), 1)
            distance *= 2
        prior = torch.cat((first, state[:, :-1]), 1).reshape(-1, d, d)
        local = torch.bmm(query, kt).tril()
        output = torch.bmm(query, prior) + torch.bmm(local, u - torch.bmm(w, prior))
        output = output.view(n, h, -1, d).transpose(1, 2)[:, :length]
        return output, state[:, -1].reshape(n, h, d, d).contiguous()

    def run(q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu):
        query, key, value, step = q.float(), k.float(), v.float(), beta.float()[..., None]
        if cfg["l2norm"]:
            query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
            key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        query = query * d**-.5
        if total == 1:
            query, key, value, step = (x[:, 0] for x in (query, key, value, step))
            if initial_state is not None:
                value = value - (key[..., None] * initial_state).sum(-2)
            delta = step * value
            state = key[..., None] * delta[..., None, :]
            if initial_state is not None:
                state = state + initial_state
            if variant == "torch_delta_updated":
                y = (query[..., None] * state).sum(-2)
            else:
                y = (query * key).sum(-1, keepdim=True) * delta
                if initial_state is not None:
                    y = y + (query[..., None] * initial_state).sum(-2)
            return y[:, None].to(q.dtype), state

        if cu_seqlens is None:
            out, state = prefill(query, key, value, step, initial_state)
        else:
            # 只在清单未传 CPU 偏移量时读取设备端边界，开销计入候选耗时。
            bounds = cu_seqlens.cpu() if cu_seqlens_cpu is None else cu_seqlens_cpu
            lengths = bounds.diff().tolist()
            outputs, states = [], []
            i = 0
            while i < len(lengths):
                j = i + 1
                while j < len(lengths) and lengths[j] == lengths[i]:
                    j += 1
                ids = cu_seqlens[i:j, None] + torch.arange(lengths[i], device=q.device)
                batch = [x[0].index_select(0, ids.flatten()).view(*ids.shape, h, -1)
                         for x in (query, key, value, step)]
                chunk, final = prefill(*batch, None if initial_state is None else initial_state[i:j])
                outputs.append(chunk.reshape(1, -1, h, d))
                states.append(final)
                i = j
            out, state = torch.cat(outputs, 1), torch.cat(states)
        return out.to(q.dtype).contiguous(), state

    return run


def inputs(case, seed):
    if __package__:
        from .fla_oracle import load
    else:
        from fla_oracle import load
    args, ref = load(OP, case, seed)
    ref[0].l2norm = CASES[case]["l2norm"]
    return args, ref

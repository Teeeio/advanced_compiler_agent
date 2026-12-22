"""GLAFwdOp 的 FP32 框架候选。输入与 FLA 的两个输出由复验器提供。"""
if __package__:
    from . import gla_fla, gla_chunk, gla_recurrent
else:
    import gla_fla
    import gla_chunk
    import gla_recurrent


OP, CPU_INPUTS, check = gla_fla.OP, gla_fla.CPU_INPUTS, gla_fla.check
CASES = {
    name: dict(cfg, backend="torch", large=cfg["shape"][1] >= 4096,
               chunks=(cfg["shape"][1] + 63) // 64 +
               (len(cfg["lengths"]) - 1 if cfg["packed"] and not cfg["cpu_offsets"] else 0))
    for name, cfg in gla_fla.CASES.items()
}


def variants(case):
    if CASES[case]["shape"][1] == 1:
        return gla_recurrent.variants(case)
    return gla_chunk.variants(case)


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    scale = CASES[case]["scale"]

    def run(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
        b, s, h, d = q.shape
        if s == 1:
            # 解码保留 FP32 新状态，投影后才按原精度存储输出。
            x = q[:, 0].float() * scale
            state = k[:, 0].float().unsqueeze(-1) * v[:, 0].float().unsqueeze(-2)
            if initial_state is not None:
                state = state + initial_state * g[:, 0].float().exp().unsqueeze(-1)
            if variant == "torch_gla_sum":
                y = (x.unsqueeze(-1) * state).sum(-2)
            else:
                y = torch.bmm(x.reshape(-1, 1, d), state.reshape(-1, d, d)).view(b, h, d)
            return y[:, None].to(q.dtype), state

        # 每个实际请求从独立的 64 行块开始。无 CPU 副本时只用段数估计容量，
        # 真实段首、段尾与 token 映射均从设备端偏移计算，计时内不回读设备。
        size = 64
        count = (s + size - 1) // size
        if cu_seqlens is not None:
            cu = cu_seqlens
            if cu_seqlens_cpu is not None:
                count = sum((n + size - 1) // size for n in cu_seqlens_cpu.diff().tolist())
            else:
                count += cu.numel() - 2
            blocks = (cu[1:] - cu[:-1] + size - 1) // size
            ends = blocks.cumsum(0)
            starts = ends - blocks
            rows = torch.arange(s, device=q.device, dtype=cu.dtype)
            owner = (rows[:, None] >= cu[1:]).sum(1)
            packed = rows + (starts * size - cu[:-1]).index_select(0, owner)
            q, k, v, g = (t.new_zeros((1, count * size, h, d)).index_copy_(1, packed, t)
                          for t in (q, k, v, g))
        elif count * size > s:
            # 空位的对数门和 K、V 都为零，因此不改变段尾状态。
            q, k, v, g = (torch.nn.functional.pad(t, (0, 0, 0, 0, 0, count * size - s))
                          for t in (q, k, v, g))

        x, key, value, gate = (t.transpose(1, 2).reshape(-1, size, d).float() for t in (q, k, v, g))
        prefix = gate.cumsum(1)
        qg = x * scale * prefix.exp()
        score = torch.bmm(qg, (key * (-prefix).exp()).transpose(1, 2)).tril()
        local = torch.bmm(score, value)
        adjusted = key * (prefix[:, -1:] - prefix).exp()
        updates = torch.bmm(adjusted.transpose(1, 2), value).view(b * h, count, d, d)
        factors = prefix[:, -1].exp().view(b * h, count, d, 1)
        first = x.new_zeros((b * h, 1, d, d))
        if cu_seqlens is None:
            if initial_state is not None:
                first = initial_state.reshape(b * h, 1, d, d)
                updates[:, :1] += factors[:, :1] * first
        else:
            # 段首把初态计入本块更新，再把来自上一段的系数清零。
            initial = (x.new_zeros((h, len(starts), d, d)) if initial_state is None
                       else initial_state.transpose(0, 1).contiguous())
            decay = factors.index_select(1, starts)
            updates.index_copy_(1, starts, updates.index_select(1, starts) + decay * initial)
            factors.index_copy_(1, starts, torch.zeros_like(decay))

        if variant == "torch_gla_pairs":
            # _pairs 接收 2 的幂次块数。只扩展扫描临时量，不增加注意力块计算。
            extra = (1 << (count - 1).bit_length()) - count
            if extra:
                factors, updates = (torch.nn.functional.pad(t, (0, 0, 0, 0, 0, extra))
                                    for t in (factors, updates))
            states = gla_chunk._pairs(factors, updates)[:, :count]
        else:
            states = updates
            step = 1
            while step < count:
                merged = states[:, step:] + factors[:, step:] * states[:, :-step]
                states = torch.cat((states[:, :step], merged), dim=1)
                factors = torch.cat((factors[:, :step], factors[:, step:] * factors[:, :-step]), dim=1)
                step *= 2
        prior = torch.cat((first, states[:, :-1]), dim=1)
        if cu_seqlens is not None:
            prior.index_copy_(1, starts, initial)
            final = states.index_select(1, ends - 1).transpose(0, 1).contiguous()
        else:
            final = states[:, -1].reshape(b, h, d, d).contiguous()
        y = (torch.bmm(qg, prior.reshape(-1, d, d)) + local).view(b, h, count * size, d)
        y = y.transpose(1, 2)
        out = y.index_select(1, packed) if cu_seqlens is not None else y[:, :s]
        return out.to(q.dtype).contiguous(), final

    return run


def inputs(case, seed):
    if __package__:
        from .fla_oracle import load
    else:
        from fla_oracle import load
    return load(OP, case, seed)

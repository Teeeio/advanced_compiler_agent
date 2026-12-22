"""DS-v3 与 Kimi K2 路由。保留原专家全集、近同分组和专家的所有合规选择。"""
from itertools import combinations
from zlib import crc32

if __package__:
    from . import moe_fused_more as fused
    from .moe_fused_experts_xl import projection
    from .moe_grouped_up import sample
else:
    import moe_fused_more as fused
    from moe_fused_experts_xl import projection
    from moe_grouped_up import sample

OP, variants = "FusedMoEFwdOp", fused.variants
CASES = {
    f"{label}-{stage}-bfloat16": dict(
        shape=[256, 4096, 7168], other_shape=[t, 7168], k=8, shared=0, scale=scale,
        groups=groups, keep=keep, dtype="bfloat16", backend="torch", large=True, chunks=32,
    )
    for label, groups, keep, scale in (("ds-v3-grouped", 8, 4, 2.5), ("kimi-k2", 1, 1, 2.827))
    for stage, t in (("decode", 512), ("prefill", 4096))
}


def cpu_routes(selection, cfg):
    """原 _Router 的组边界。组内沿用 moe_fused_more.admissible 的逐专家判据。"""
    import torch

    k, groups, keep = cfg["k"], cfg["groups"], cfg["keep"]
    if groups == 1:
        ids = selection.topk(k, sorted=False).indices
        return ids, dict(fused.admissible(selection, ids))

    # 加偏置时，每组取前两个分数之和。稳定排序使相同分数先选低编号。
    by_group = selection.view(len(selection), groups, -1)
    totals = by_group.topk(2).values.sum(-1)
    order = totals.sort(descending=True, stable=True)
    kept = torch.zeros_like(totals, dtype=torch.bool).scatter_(1, order.indices[:, :keep], True)
    allowed = by_group.masked_fill(~kept[:, :, None], -torch.inf).flatten(1)
    ids = allowed.topk(k, sorted=False).indices
    near = dict(fused.admissible(allowed, ids))
    last = order.values[:, keep - 1]
    slack = 1e-5 * last.abs() + 1e-6
    # 两倍容差仅筛出待枚举行，合规组集用一倍容差判定。
    for row in (order.values[:, keep] >= last - 2 * slack).nonzero().flatten().tolist():
        forced = (totals[row] > last[row] + slack[row]).nonzero().flatten().tolist()
        pool = [i for i in (totals[row] >= last[row] - slack[row]).nonzero().flatten().tolist() if i not in forced]
        choices = near.setdefault(row, [ids[row]])
        seen = {frozenset(idx.tolist()) for idx in choices}
        for rest in combinations(pool, keep - len(forced)):
            mask = torch.zeros(groups, dtype=torch.bool)
            mask[forced + list(rest)] = True
            if torch.equal(mask, kept[row]):
                continue
            other = by_group[row].masked_fill(~mask[:, None], -torch.inf).reshape(1, -1)
            best = other.topk(k, sorted=False).indices
            routes = dict(fused.admissible(other, best)).get(0, [best[0]])
            for idx in routes:
                key = frozenset(idx.tolist())
                if key not in seen:
                    seen.add(key)
                    choices.append(idx.sort().values)
        if len(choices) > 64:
            raise ValueError("more than 64 admissible routings")
    return ids, near


def make_inputs(cfg, seed):
    import torch

    t, h = cfg["other_shape"]
    e, n, _ = cfg["shape"]
    s, scale = cfg["shared"], cfg["scale"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = sample((t, h), dtype, gen, .1)
    # 原清单先物化全套输入，再替换 gating 和 correction_bias 的随机流。
    torch.randn(t, e, generator=gen, device="cpu")
    gu = sample(cfg["shape"], dtype, gen, .02)
    down = sample((e, h, n // 2), dtype, gen, .02)
    torch.randn(e, generator=gen, device="cpu")
    if s:
        sg = sample((2 * s, h), dtype, gen, .02)
        sd = sample((h, s), dtype, gen, .02)
    name = b"FusedMoESharedExpertWorkload:" if s else b"FusedMoEWorkload:"
    router = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(name))
    logits = torch.randn(t, e, generator=router, device="cpu")
    bias = torch.randn(e, generator=router, device="cpu") * .1
    scores = logits.sigmoid()
    ids, near = cpu_routes(scores + bias, cfg)
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True)

    # 按专家编号累加。交换投影后的两半来生成原 gate-up-swapped 负例，
    # 避免再分配一份完整输出通道互换后的门权重。
    out = torch.zeros_like(x, dtype=torch.float32)
    wrong = torch.zeros_like(out)
    for i in range(e):
        token, rank = (ids == i).nonzero(as_tuple=True)
        if token.numel():
            gate, up = (x[token].float() @ gu[i].float().T).chunk(2, -1)
            w = down[i].float().T
            for left, right, dest in ((gate, up, out), (up, gate, wrong)):
                z = (torch.nn.functional.silu(left) * right) @ w
                dest.index_add_(0, token, z * weights[token, rank, None])
    ref = (out * scale).to(dtype)
    ref.alternatives = {}
    for row, routes in near.items():
        # 对近同分行按 _routed_reference_rows 用单行乘法重算各组中的所有允许选择。
        experts = {i for choice in routes for i in choice.tolist()}
        values = {i: fused.routed.expert.reference(x[row:row + 1], gu, down, (), i, rounded=False)[0]
                  for i in experts}
        candidates = []
        for choice in routes:
            w = scores[row, choice]
            total = torch.zeros(h, dtype=torch.float32)
            for i, weight in sorted(zip(choice.tolist(), (w / w.sum()).tolist())):
                total += values[i] * weight
            candidates.append((total * scale).to(dtype))
        ref.alternatives[row] = candidates
    try:
        fused.check((wrong * scale).to(dtype), ref)
    except AssertionError:
        pass
    else:
        raise AssertionError("gate/up swap did not fail the original MoE bounds")
    args = x, logits, gu, down, bias
    if s:
        shared = fused.routed.expert.reference(x, sg[None], sd[None], (), 0, rounded=False).to(dtype)
        return (*args, sg, sd), (shared, ref)
    return args, ref


def make_build(cfg, variant):
    import torch

    t, h = cfg["other_shape"]
    k, groups, keep = cfg["k"], cfg["groups"], cfg["keep"]
    pad = (-t) % (cfg["shape"][0] // k)
    project = projection(variant, cfg["chunks"])

    def run(x, logits, gu, down, bias, *shared):
        # 加偏置只改变选择，权重仍取原 sigmoid 分数。设备端独立计算分组和专家。
        scores = logits.sigmoid()
        selection = scores + bias
        if groups > 1:
            grouped = selection.view(t, groups, -1)
            totals = grouped.topk(2).values.sum(-1)
            kept = totals.topk(keep).indices
            allowed = torch.zeros_like(totals, dtype=torch.bool).scatter_(1, kept, True)
            selection = grouped.masked_fill(~allowed[:, :, None], -torch.inf).flatten(1)
        ids = selection.topk(k, sorted=False).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(1, keepdim=True)
        rows = x
        if pad:
            # 令路由槽数整除专家数。虚拟 token 的权重为 0，计入填充开销。
            rows = torch.cat((x, x.new_zeros((pad, h))))
            ids = torch.cat((ids, ids.new_zeros((pad, k))))
            weights = torch.cat((weights, weights.new_zeros((pad, k))))
        # 先按 FP32 归约，乘路由倍率后只舍入一次。
        acc = torch.empty_like(rows, dtype=torch.float32)
        project(acc, rows, gu, down, weights, ids.int())
        out = (acc[:t] * cfg["scale"]).to(x.dtype)
        if shared:
            sg, sd = shared
            y = fused.routed.expert.project(x[None], sg[None], sd[None], (), variant, rounded=False)
            return y[0].to(x.dtype), out
        return out

    return run


def check(out, expected):
    if isinstance(expected, tuple):
        fused.routed.check(out[0], expected[0])
        out, expected = out[1], expected[1]
    fused.check(out, expected)


def inputs(case, seed):
    return make_inputs(CASES[case], seed)


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    return make_build(CASES[case], variant)

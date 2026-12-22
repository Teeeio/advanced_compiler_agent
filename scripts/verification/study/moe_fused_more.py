"""FusedMoEFwdOp 的无分组 softmax 路由。按原 _Router 枚举近同分 token 的合规专家集。"""
from itertools import combinations
from math import comb
from zlib import crc32

if __package__:
    from . import moe_fused_experts_more as routed
else:
    import moe_fused_experts_more as routed


OP = "FusedMoEFwdOp"
variants = routed.variants
CASES = {
    name: routed.CASES[name] for name in (
        "qwen3-235b-decode-bfloat16", "qwen3-235b-decode-float16", "qwen3-235b-prefill-bfloat16",
    )
}
CASES["qwen3-30b-decode-b32-bfloat16"] = dict(shape=[128, 1536, 2048], other_shape=[32, 2048], k=8,
                                              dtype="bfloat16", backend="torch", large=True, chunks=8, bias=False)
CASES.update({name: cfg for name, cfg in routed.CASES.items() if name.startswith("gpt-oss-120b")})
CASES["gpt-oss-20b-prefill-bfloat16"] = dict(shape=[32, 5760, 2880], other_shape=[1024, 2880], k=4,
                                            dtype="bfloat16", backend="torch", large=True, chunks=4, bias=True)


def admissible(scores, ids):
    """workloads.moe._Router 在无分组、无 correction_bias 时的边界和枚举规则。"""
    import torch

    k = ids.shape[1]
    kth = scores.gather(1, ids).amin(-1, keepdim=True)
    outside = scores.scatter(1, ids, -torch.inf)
    reach = 2 * (1e-5 * kth.abs() + 1e-6)
    rows = (outside >= kth - reach).any(1).nonzero().flatten().tolist()
    for row in rows:
        s = scores[row]
        top = s.topk(k).values.sort().values
        forced = (s > kth[row] + reach[row]).nonzero().flatten().tolist()
        pool = [i for i in (s >= kth[row] - reach[row]).nonzero().flatten().tolist() if i not in forced]
        need = k - len(forced)
        if comb(len(pool), need) > 64 * k:
            raise ValueError("too many candidate routings")
        routes = [ids[row]]
        canonical = set(ids[row].tolist())
        for rest in combinations(pool, need):
            chosen = sorted(forced + list(rest))
            if set(chosen) != canonical and ((s[chosen].sort().values - top).abs() <= 1e-5 * top.abs() + 1e-6).all():
                routes.append(torch.tensor(chosen))
        if len(routes) > 64:
            raise ValueError("more than 64 admissible routings")
        yield row, routes


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, e, k = cfg["other_shape"][0], cfg["shape"][0], cfg["k"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(cfg["other_shape"], generator=gen, device="cpu").to(getattr(torch, cfg["dtype"])).mul_(.1)
    torch.randn(t, e, generator=gen, device="cpu")  # 清单的 gating 随后由专用随机流替换。
    gu, down = routed.expert.weights(cfg, gen)
    bias = routed.expert.biases(cfg, gen, x, gu, down, routed=True)
    router = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(b"FusedMoEWorkload:"))
    logits = torch.randn(t, e, generator=router, device="cpu")
    scores = logits.softmax(-1)
    ids = scores.topk(k, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True)
    out = routed.reference(x, gu, down, weights, ids, bias)
    # 原 _routed_reference_rows 对近同分行用单行乘法重算，包含规范选择本身。
    out.alternatives = {}
    for row, choices in admissible(scores, ids):
        experts = {i for chosen in choices for i in chosen.tolist()}
        values = {i: routed.expert.reference(x[row:row+1], gu, down, bias, i, rounded=False)[0]
                  for i in experts}
        refs = []
        for chosen in choices:
            w = scores[row, chosen]
            total = torch.zeros(x.shape[1], dtype=torch.float32)
            for i, weight in sorted(zip(chosen.tolist(), (w / w.sum()).tolist())):
                total += values[i] * weight
            refs.append(total.to(x.dtype))
        out.alternatives[row] = refs
    return (x, logits, gu, down, *bias), out


def build(case, variant):
    cfg = CASES[case]

    def run(x, logits, gu, down, *bias):
        # 归一化、选专家和路由全部在设备计时内，不能沿用 CPU 的选择。
        values, ids = logits.softmax(-1).topk(cfg["k"], sorted=False)
        weights = values / values.sum(1, keepdim=True)
        return routed.route(x, gu, down, weights, ids.int(), bias, variant, cfg["chunks"])

    return run


def check(out, expected):
    import torch

    choices = expected.alternatives
    target = expected.clone() if choices else expected
    for row, refs in choices.items():
        # _admissible_reference 先筛逐点容差，再最小化该行对整体误差 E-1e-4*D 的贡献。
        actual = out[row].double()
        allowed = []
        for ref in refs:
            y = ref.double()
            if torch.allclose(actual, y, atol=.01, rtol=.01):
                share = (actual - y).square().sum() - 1e-4 * (actual.square() + y.square()).sum()
                allowed.append((share, ref))
        if not allowed:
            raise AssertionError(f"token {row} does not match any admissible routing")
        target[row] = min(allowed, key=lambda item: item[0])[1]
    routed.check(out, target)

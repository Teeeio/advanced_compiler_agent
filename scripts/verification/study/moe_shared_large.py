"""GLM-4.5 融合共享专家。分别核对完整共享输出和乘 2.5 后的路由输出。"""
from zlib import crc32

if __package__:
    from . import moe_fused_more as fused
else:
    import moe_fused_more as fused

OP = "FusedMoESharedExpertFwdOp"
variants = fused.variants
expert = fused.routed.expert
CASES = {
    f"glm45-t{t}-bfloat16": dict(shape=[160, 3072, 5120], other_shape=[t, 5120], shared=1536, k=8,
                                 scale=2.5, dtype="bfloat16", backend="torch", large=True, chunks=10)
    for t in (1, 32, 64, 128, 512, 2048, 4096)
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    t, h = cfg["other_shape"]
    e, s, scale = cfg["shape"][0], cfg["shared"], cfg["scale"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(t, h, device="cpu", generator=gen).bfloat16().mul_(.1)
    # 清单先物化全部输入，再用工作负载独立的生成器替换 logits 和 correction_bias。
    torch.randn(t, e, device="cpu", generator=gen)
    gu, down = expert.weights(cfg, gen)
    torch.randn(e, device="cpu", generator=gen)
    sg, sd = (torch.randn(dims, device="cpu", generator=gen).bfloat16().mul_(.02)
              for dims in ((2 * s, h), (h, s)))
    router = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(b"FusedMoESharedExpertWorkload:"))
    logits = torch.randn(t, e, device="cpu", generator=router)
    bias = torch.randn(e, device="cpu", generator=router) * .1
    shared = expert.reference(x, sg[None], sd[None], (), 0, rounded=False).bfloat16()
    # 只有选择使用偏置。权重来自原始 sigmoid，并在每个 token 的八个专家间重新归一化。
    scores = logits.sigmoid()
    selection = scores + bias
    ids = selection.topk(cfg["k"], sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True)
    routed = (fused.routed.reference(x.float(), gu, down, weights, ids, ()) * scale).bfloat16()
    routed.alternatives = {}
    for row, choices in fused.admissible(selection, ids):
        # 对近同分行，按原 _routed_reference_rows 单独重算各允许的专家组合。
        experts = {i for chosen in choices for i in chosen.tolist()}
        values = {i: expert.reference(x[row:row + 1], gu, down, (), i, rounded=False)[0] for i in experts}
        refs = []
        for chosen in choices:
            w = scores[row, chosen]
            total = torch.zeros(h, dtype=torch.float32)
            for i, weight in sorted(zip(chosen.tolist(), (w / w.sum()).tolist())):
                total += values[i] * weight
            refs.append((total * scale).bfloat16())
        routed.alternatives[row] = refs
    return (x, logits, gu, down, bias, sg, sd), (shared, routed)


def build(case, variant):
    import torch

    cfg = CASES[case]
    t, h = cfg["other_shape"]
    e, k = cfg["shape"][0], cfg["k"]
    pad = (-t) % (e // k)

    def run(x, logits, gu, down, bias, sg, sd):
        shared = expert.project(x[None], sg[None], sd[None], (), variant, rounded=False)[0]
        scores = logits.sigmoid()
        ids = (scores + bias).topk(k, sorted=False).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(1, keepdim=True)
        # 复用按专家分块的路由。补零使总槽数整除 E，保留全部真实路由，计入填充开销。
        x = torch.cat((x, x.new_zeros((pad, h))))
        ids = torch.cat((ids, ids.new_zeros((pad, k))))
        weights = torch.cat((weights, weights.new_zeros((pad, k))))
        z = fused.routed.route(x.float(), gu, down, weights, ids.int(), (), variant, cfg["chunks"])
        return shared.bfloat16(), (z[:t] * cfg["scale"]).bfloat16()

    return run


def check(out, expected):
    fused.routed.check(out[0], expected[0])
    fused.check(out[1], expected[1])

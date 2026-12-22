"""FusedMoEExpertsFwdOp，GPT-OSS-20B 框架对照。路由、填充和归约均在计时区内。"""
import random
from zlib import crc32

if __package__:
    from .moe_expert import activate, project, variants
else:
    from moe_expert import activate, project, variants

OP = "FusedMoEExpertsFwdOp"
CASES = {
    "gpt-oss-20b-prefill-bfloat16": dict(shape=[32, 5760, 2880], other_shape=[1024, 2880], k=4,
                                        dtype="bfloat16", backend="torch", large=True, chunks=4),
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, n, h = cfg["shape"]
    t, k = cfg["other_shape"][0], cfg["k"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.randn(t, h, generator=gen, device="cpu")  # 原调用只写输出的随机数消耗
    x, gu, down = (torch.randn(dims, generator=gen, device="cpu").bfloat16().mul_(scale) for dims, scale in
                   (((t, h), .1), ((e, n, h), .02), ((e, h, n//2), .02)))
    weights = torch.randn(t, k, generator=gen, device="cpu").softmax(-1)
    rng = random.Random(1235 ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(e), k) for _ in range(t)], dtype=torch.int32, device="cpu")
    bg, bd = (torch.randn(e, w, generator=gen, device="cpu").bfloat16() for w in (n, h))
    # workloads.moe._scale_routed 的两段标定，均使用原始首 64 行和专家 0。
    rows = x[:64].float()
    gu.mul_(4. / (rows @ gu[0].float().T).std().item())
    sample = rows @ gu[0].float().T
    bg.mul_(.5 * sample.std().item())
    act = activate(sample + bg[0].float())
    down.mul_(.1 / (act @ down[0].float().T).std().item())
    bd.mul_(.5 * (act @ down[0].float().T).std().item())
    out = torch.zeros(t, h, dtype=torch.float32, device="cpu")
    for i in range(e):
        token, rank = (ids == i).nonzero(as_tuple=True)
        y = x[token].float() @ gu[i].float().T + bg[i].float()
        z = activate(y) @ down[i].float().T + bd[i].float()
        out.index_add_(0, token, z * weights[token, rank, None])
    return (x, gu, down, weights, ids, bg, bd), out.bfloat16()


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    e, _, h = CASES[case]["shape"]
    chunks = CASES[case]["chunks"]

    def run(x, gu, down, weights, ids, bg, bd):
        # 每个专家至多多占一个不满块。全量路由分成 e 个满块的总行数，
        # 加上不满块，2e 个块足够覆盖任意合法分布，无需回读设备或截断路由。
        flat = ids.flatten()
        r, m = flat.numel(), flat.numel() // e
        route = torch.arange(r, device=x.device, dtype=torch.int32)
        experts = torch.arange(e, device=x.device, dtype=torch.int32)
        counts = (experts[:, None] == flat).sum(1, dtype=torch.int32)
        sizes = (counts + m - 1) // m
        ends = sizes.cumsum(0, dtype=torch.int32)
        starts = ends - sizes
        offsets = counts.cumsum(0, dtype=torch.int32) - counts
        block = torch.arange(2*e, device=x.device, dtype=torch.int32)
        owner = (block[:, None] >= ends).sum(1).clamp_max(e - 1)
        order = torch.argsort(flat * r + route)
        first = offsets[owner] + (block - starts[owner]) * m
        slots = first[:, None] + torch.arange(m, device=x.device, dtype=torch.int32)
        token = order[slots.clamp_max(r - 1).long()] // ids.shape[1]
        packed = x.index_select(0, token.flatten()).view(2*e, m, h)
        results = []
        for rows, idx in zip(packed.chunk(chunks), owner.chunk(chunks)):
            selected = (v.index_select(0, idx) for v in (gu, down, bg, bd))
            results.append(project(rows, *selected, variant, round_activation=False))
        # 仅取真实路由对应的槽，按原顺序加权。填充和空块中的值不会参与结果。
        pos = starts * m - offsets
        packed_ids = route + pos[flat[order].long()]
        inverse = torch.empty_like(route).scatter_(0, order, packed_ids)
        routed = torch.cat(results).view(-1, h).index_select(0, inverse.long())
        return (routed.view(*ids.shape, h) * weights.unsqueeze(-1)).sum(1).bfloat16()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=.01, rtol=.01)
    a, b = out.double(), expected.double()
    if not ((a - b) ** 2).sum() <= 1e-4 * (a*a + b*b).sum():
        raise AssertionError("normalized squared error exceeds 1e-4")

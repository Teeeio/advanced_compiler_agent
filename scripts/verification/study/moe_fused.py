"""FusedMoEFwdOp，Qwen3-30B 单 token。路由及权重选取均在计时范围内。"""
from zlib import crc32

OP = "FusedMoEFwdOp"
CASES = {
    "qwen3-30b-decode-b1-bfloat16": dict(shape=[128, 1536, 2048], other_shape=[1, 2048],
                                        k=8, dtype="bfloat16", backend="torch", large=True, chunks=1),
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, n, h = cfg["shape"]
    k = cfg["k"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, h, generator=gen, device="cpu").bfloat16().mul_(.1)
    torch.randn(1, e, generator=gen, device="cpu")  # 原始 gating 随后被该 workload 的独立采样替换
    gu, down = (torch.randn(dims, generator=gen, device="cpu").bfloat16().mul_(.02)
                for dims in ((e, n, h), (e, h, n//2)))
    router = torch.Generator(device="cpu").manual_seed(1235 ^ crc32(b"FusedMoEWorkload:"))
    logits = torch.randn(1, e, generator=router, device="cpu")
    scores = logits.softmax(-1)
    ids = scores.topk(k, sorted=False).indices
    boundary = scores.gather(1, ids).min()
    outside = scores.scatter(1, ids, -torch.inf).max()
    # 原 _Router 的同分枚举条件。只验证清单固定的单行、无歧义路由。
    if outside >= boundary - 2 * (1e-5 * boundary.abs() + 1e-6):
        raise ValueError("ambiguous route requires enumerating admissible experts")
    values = scores.gather(1, ids)
    weights = values / values.sum(1, keepdim=True)
    out = torch.zeros_like(x, dtype=torch.float32)
    for rank in ids[0].argsort().tolist():
        i = ids[0, rank].item()
        gate, up = (x.float() @ gu[i].float().T).chunk(2, -1)
        product = (torch.nn.functional.silu(gate) * up) @ down[i].float().T
        out += product * weights[0, rank]
    return (x, logits, gu, down), out.bfloat16()


def variants(case):
    return {
        "torch_bmm_stacked": "计算路由并合并门控和上投影",
        "torch_bmm_split": "计算相同路由并分别执行门控和上投影",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    k = CASES[case]["k"]

    def run(x, logits, gu, down):
        values, ids = logits.softmax(-1).topk(k, sorted=False)
        weights = values / values.sum(1, keepdim=True)
        idx = ids.flatten()
        rows = x.float().expand(k, -1).unsqueeze(1)
        w = gu.index_select(0, idx)
        if variant == "torch_bmm_stacked":
            gate, up = torch.bmm(rows, w.float().transpose(1, 2)).chunk(2, -1)
        else:
            gate, up = (torch.bmm(rows, part.float().transpose(1, 2)) for part in w.chunk(2, 1))
        act = torch.nn.functional.silu(gate) * up
        routed = torch.bmm(act, down.index_select(0, idx).float().transpose(1, 2))
        return (weights.reshape(1, k, 1) * routed.transpose(0, 1)).sum(1).bfloat16()

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, atol=.01, rtol=.01)
    a, b = out.double(), expected.double()
    if not ((a - b) ** 2).sum() <= 1e-4 * (a*a + b*b).sum():
        raise AssertionError("normalized squared error exceeds 1e-4")

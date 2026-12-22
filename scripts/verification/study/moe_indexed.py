"""IndexedExpertMLPFwdOp 框架对照，覆盖 Qwen3-235B 的两个原尺寸用例。

shape 是 gate/up 权重，other_shape 是 token 输入。两方案均按路由编号分批读取
完整权重，计入索引、类型转换、三次投影、激活、加权归约和输出写入。
"""
import random
from zlib import crc32

OP = "IndexedExpertMLPFwdOp"
CASES = {
    f"qwen3-235b-t32-{dtype}": dict(shape=[128, 3072, 4096], other_shape=[32, 4096],
                                    k=8, dtype=dtype, backend="torch", large=True, chunks=4)
    for dtype in ("float16", "bfloat16")
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    e, width, h = cfg["shape"]
    t, k = cfg["other_shape"][0], cfg["k"]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 原调用首个参数是只写输出，保留其随机数消耗。两个方案在计时内生成输出。
    torch.randn(t, h, device="cpu", generator=gen)
    x, gate_up, down = (torch.randn(dims, device="cpu", generator=gen).to(dtype).mul_(scale)
                        for dims, scale in (((t, h), .1), ((e, width, h), .02), ((e, h, width//2), .02)))
    weights = torch.randn(t, k, device="cpu", generator=gen).softmax(-1)
    # 清单对 topk_ids 使用固定采样器。两次复验的浮点输入和路由权重独立生成。
    rng = random.Random(1235 ^ crc32(f"{OP}:topk_ids".encode()))
    ids = torch.tensor([rng.sample(range(e), k) for _ in range(t)], device="cpu", dtype=torch.int32)
    output = torch.zeros(t, h, dtype=torch.float32, device="cpu")
    for i in range(e):
        tokens, ranks = (ids == i).nonzero(as_tuple=True)
        if tokens.numel():
            gate, up = (x[tokens].float() @ gate_up[i].float().T).chunk(2, -1)
            product = (torch.nn.functional.silu(gate) * up) @ down[i].float().T
            output.index_add_(0, tokens, product * weights[tokens, ranks, None])
    return (x, gate_up, down, weights, ids), output.to(dtype)


def variants(case):
    return {
        "torch_bmm_stacked": "按路由取权重，门控和上投影合并做一次批量矩阵乘",
        "torch_bmm_split": "按相同路由取权重，分别转换并计算门控和上投影",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    chunks = CASES[case]["chunks"]

    def run(x, gate_up, down, weights, ids):
        routes = ids.flatten().long()
        rows = x.float().repeat_interleave(ids.shape[1], dim=0).unsqueeze(1)
        outputs = []
        for hidden, idx in zip(rows.chunk(chunks), routes.chunk(chunks)):
            # 每批 64 个路由，FP32 门控和上投影的权重合计 3 GiB。
            w = torch.index_select(gate_up, 0, idx)
            if variant == "torch_bmm_stacked":
                gate, up = torch.bmm(hidden, w.float().transpose(1, 2)).chunk(2, -1)
            else:
                gate, up = (torch.bmm(hidden, part.float().transpose(1, 2)) for part in w.chunk(2, 1))
            del w
            act = torch.nn.functional.silu(gate) * up
            proj = torch.index_select(down, 0, idx).float().transpose(1, 2)
            outputs.append(torch.bmm(act, proj))
            del proj
        routed = torch.cat(outputs).reshape(*ids.shape, x.shape[1])
        return (routed * weights.unsqueeze(-1)).sum(1).to(x.dtype)

    return run


def check(out, expected):
    import torch

    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    a, b = out.double(), expected.double()
    if not ((a - b) ** 2).sum() <= 1e-4 * (a*a + b*b).sum():
        raise AssertionError("normalized squared error exceeds 1e-4")

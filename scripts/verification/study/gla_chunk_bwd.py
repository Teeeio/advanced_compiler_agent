"""GLA 分块反向。以顺序分块的 CPU 自动微分核对两种并行前缀的四项 FP32 梯度。"""
if __package__:
    from . import gla_chunk
else:
    import gla_chunk

OP = "GLAChunkBwdOp"
CASES = {f"train-{key.split('-')[0]}-{cfg['dtype']}": dict(cfg, initial=False, forward=key)
         for key, cfg in gla_chunk.CASES.items()}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, s, h, d = cfg["shape"]
    size = cfg["chunk_size"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, cfg["dtype"])
    q, k, v, raw = [torch.randn(b, s, h, d, generator=rng).to(dtype) for _ in range(4)]
    states = torch.randn(b, s // size + 1, h, d, d, generator=rng)
    do = torch.randn(b, s, h, d, generator=rng).to(dtype)
    dht = torch.randn(b, h, d, d, generator=rng)
    gate = -torch.rand(raw.shape, generator=rng).to(dtype)
    args = q * 0.1, k * 0.1, v * 0.1, gate, states * 0.1, do * 0.1, dht * 0.1

    # GLAChunkwiseCall 只读取 h[:, 0]，其余块状态由原参考重新计算。
    leaves = [x.float().requires_grad_() for x in args[:4]]
    q, k, v, g = leaves
    q = q * cfg["scale"]
    gates = g.reshape(b, -1, size, h, d).cumsum(2).reshape_as(g)
    state = args[4][:, 0]
    mask = torch.ones(size, size).tril()
    outputs = []
    for start in range(0, s, size):
        sl = slice(start, start + size)
        step = gates[:, sl]
        scaled = q[:, sl] * step.exp()
        history = torch.einsum("bthk,bhkv->bthv", scaled, state)
        score = torch.einsum("bihk,bjhk->bhij", scaled, k[:, sl] * (-step).exp())
        outputs.append(history + torch.einsum("bhij,bjhv->bihv", score * mask, v[:, sl]))
        update = k[:, sl] * (step[:, -1:] - step).exp()
        state = state * step[:, -1].exp().unsqueeze(-1) + torch.einsum("bthk,bthv->bhkv", update, v[:, sl])
    loss = (torch.cat(outputs, 1) * args[5].float()).sum() + (state * args[6]).sum()
    return args, torch.autograd.grad(loss, leaves)


def variants(case):
    return {"torch_bwd_doubling": "对倍增前缀求梯度", "torch_bwd_pairs": "对相邻成对合并的前缀求梯度"}


def build(case, variant):
    import torch
    forward = gla_chunk.build(CASES[case]["forward"], variant.replace("_bwd_", "_gla_"))

    def run(q, k, v, g, states, do, dht):
        leaves = [x.detach().float().requires_grad_() for x in (q, k, v, g)]
        out, final = forward(*leaves, states[:, 0].contiguous())
        return torch.autograd.grad((out, final), leaves, (do.float(), dht))

    return run


def check(out, expected):
    import torch
    for value, ref in zip(out, expected, strict=True):
        torch.testing.assert_close(value, ref, atol=0.01 * ref.abs().max().item(), rtol=0)

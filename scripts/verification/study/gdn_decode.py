"""GDNFwdOp 的四个台账单步用例。排除需要分块 FP64 参考的七个长序列。"""

OP = "GDNFwdOp"
CASES = {
    f"{label}-float16": dict(shape=[b, 1, h, 128], value_heads=hv, dtype="float16", backend="torch")
    for label, b, h, hv in (("decode-b1", 1, 16, 16), ("decode-b8", 8, 32, 32),
                            ("q35-gva-decode-b1", 1, 16, 32), ("q35-gva-decode-b8", 8, 16, 32))
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    b, seq, heads, d = cfg["shape"]
    hv = cfg["value_heads"]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # 与 GDNFwdCall 一致。先物化所有张量，最后才重采样对数门值和步长。
    q, k, v, raw_g, raw_beta = (torch.randn(shape, device="cpu", generator=rng).half()
                                for shape in (cfg["shape"], cfg["shape"], (b, seq, hv, d),
                                              (b, seq, hv), (b, seq, hv)))
    state = torch.randn(b, hv, d, d, device="cpu", generator=rng) * .01
    g = -torch.rand(raw_g.shape, device="cpu", generator=rng).half()
    beta = torch.rand(raw_beta.shape, device="cpu", generator=rng).half() * .5
    args = (q * .1, k * .1, v * .1, g, beta, state)
    # gdn_ref 单步分支。每组值头共享同一对查询和键，状态各自独立。
    query = args[0][:, 0].float().repeat_interleave(hv // heads, dim=1) * d**-.5
    key = args[1][:, 0].float().repeat_interleave(hv // heads, dim=1)
    decay = g[:, 0].float().exp()
    old = torch.einsum("nhkv,nhk->nhv", state, key)
    value = beta[:, 0].float().unsqueeze(-1) * (args[2][:, 0].float() - decay.unsqueeze(-1) * old)
    new = decay[..., None, None] * state + key.unsqueeze(-1) * value.unsqueeze(-2)
    out = torch.einsum("nhk,nhkv->nhv", query, new)[:, None]
    return args, (out.half(), new)


def variants(case):
    return {
        "torch_gdn_sum": "按共享键分组广播，沿完整 128 维键轴归约",
        "torch_gdn_split": "按共享键分组广播，先按 32 维分段归约，再合并四段",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    b, _, h, d = cfg["shape"]
    group = cfg["value_heads"] // h

    def project(key, memory):
        products = key * memory
        if variant == "torch_gdn_split":
            return products.view(b, h, group, 4, 32, d).sum(-2).sum(-2)
        return products.sum(-2)

    def run(q, k, v, g, beta, state):
        memory = state.view(b, h, group, d, d)
        key = k.float().view(b, h, 1, d, 1)
        query = q.float().view(b, h, 1, d, 1) * d**-.5
        decay = g.float().exp().view(b, h, group, 1)
        step = beta.float().view(b, h, group, 1)
        residual = (v.float().view(b, h, group, d) - decay * project(key, memory)) * step
        updated = memory * decay.unsqueeze(-1) + key * residual.unsqueeze(-2)
        return project(query, updated).view_as(v).half(), updated.view_as(state)

    return run


def check(out, expected):
    import torch

    # gated_verification 仅允许 FP16 输出额外跨越一个存储舍入值。FP32 末态无此豁免。
    actual, state = out
    target, target_state = expected
    if actual.dtype != target.dtype or actual.shape != target.shape:
        raise AssertionError("GDN output shape or dtype")
    adjacent = torch.nextafter(target, actual)
    torch.testing.assert_close(actual.float(), adjacent.float(), atol=6e-7, rtol=6e-7)
    torch.testing.assert_close(state, target_state, atol=6e-7, rtol=6e-7)

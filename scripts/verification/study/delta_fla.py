"""DeltaNetFwdOp 独立诊断。官方 FLA 与 CPU 逐步递推交叉检查，不参与候选排名。"""

OP = "DeltaNetFwdOp"
CPU_INPUTS = (6,)
SMOKE = ("decode-narrow-b17-bfloat16", "deltanet-1.3b-continue-bfloat16")
CASES = {
    f"{label}-{dtype}": dict(shape=[b, s, h, d], dtype=dtype, initial=initial, l2norm=l2norm,
                             packed=bool(lengths), lengths=lengths, cpu_offsets=cpu_offsets)
    for label, b, s, h, d, initial, l2norm, lengths, cpu_offsets in (
        ("prefill-2k", 2, 2048, 4, 64, False, False, None, False),
        ("prefill-8k", 2, 8192, 4, 64, False, False, None, False),
        ("prefill-16k", 2, 16384, 4, 64, False, False, None, False),
        ("prefill-4k", 1, 4096, 16, 128, False, False, None, False),
        ("prefill-12k-continued", 2, 12288, 4, 64, True, False, None, False),
        ("decode-continued", 8, 1, 32, 128, True, False, None, False),
        ("varlen-4x1k", 1, 4096, 4, 64, False, False, [1024] * 4, True),
        ("varlen-ragged", 1, 4096, 16, 128, True, False, [1, 63, 1000, 3032], False),
        ("prefill-3000", 2, 3000, 4, 64, False, False, None, False),
        ("prefill-l2norm-4k", 1, 4096, 16, 128, False, True, None, False),
        ("prefill-l2norm-ragged", 1, 3000, 6, 64, False, True, [1, 59, 937, 2003], True),
        ("decode-fresh", 8, 1, 32, 128, False, False, None, False),
        ("decode-l2norm", 4, 1, 16, 128, True, True, None, False),
        ("decode-narrow-b17", 17, 1, 6, 64, True, False, None, False),
        ("deltanet-1.3b-continue", 1, 257, 16, 128, True, True, None, False),
        ("deltanet-1.3b-decode-b32", 32, 1, 16, 128, True, True, None, False),
        ("deltanet-1.3b-cont-b4", 4, 257, 16, 128, True, True, None, False),
    )
    for dtype in (("float16", "bfloat16") if label == "decode-continued" else ("bfloat16",))
}


def _recurrent(q, k, v, beta, initial, offsets, l2norm):
    """沿用 operators/DeltaNetFwdOp/tests/test_deltanet_fwd.py 的 FP32 递推。"""
    import torch

    b, s, h, d = q.shape
    lengths = offsets.diff().tolist() if offsets is not None else [s] * b
    state = torch.zeros(len(lengths), h, d, d) if initial is None else initial.clone()
    query, key, value = (x.float().reshape(-1, h, d) for x in (q, k, v))
    step = beta.float().reshape(-1, h, 1)
    if l2norm:
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    query = query * d**-.5
    out = torch.empty_like(value)
    start = 0
    for i, length in enumerate(lengths):
        current = state[i]
        for t in range(start, start + length):
            qt, kt = query[t], key[t]
            old = torch.einsum("hk,hkv->hv", kt, current)
            delta = step[t] * (value[t] - old)
            inter = torch.einsum("hk,hkv->hv", qt, current)
            out[t] = inter + (qt * kt).sum(-1, keepdim=True) * delta
            current = current + kt[:, :, None] * delta[:, None, :]
        state[i] = current
        start += length
    output = out.view_as(v).to(q.dtype)
    output.l2norm = l2norm
    return output, state


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    shape, dtype = cfg["shape"], getattr(torch, cfg["dtype"])
    b, s, h, d = shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Call.materialize 先生成含 beta 的全部正态输入，_step_sizes 再重抽 beta。
    q, k, v = (torch.randn(shape, generator=gen).to(dtype).mul_(.1) for _ in range(3))
    torch.randn(b, s, h, generator=gen)
    offsets = torch.tensor([0, *cfg["lengths"]]).cumsum(0) if cfg["packed"] else None
    cpu_offsets = offsets.clone() if cfg["cpu_offsets"] else None
    n = len(cfg["lengths"]) if cfg["packed"] else b
    initial = torch.randn(n, h, d, d, generator=gen).mul_(.01) if cfg["initial"] else None
    beta = torch.rand(b, s, h, generator=gen).to(dtype).mul_(.5)
    args = q, k, v, beta, initial, offsets, cpu_offsets
    return args, _recurrent(*args[:6], cfg["l2norm"])


def oracle(case, q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu):
    """原 deltanet_inference_ref 仅向 FLA 传入设备偏移量的副本。"""
    from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule

    reference = fused_recurrent_delta_rule if q.shape[1] == 1 else chunk_delta_rule
    return reference(q, k, v, beta, scale=None, initial_state=initial_state, output_final_state=True,
                     cu_seqlens=None if cu_seqlens is None else cu_seqlens.clone(),
                     use_qk_l2norm_in_kernel=CASES[case]["l2norm"])


def check(out, ref):
    """沿用 DeltaNetFwdCall.verification，比较传回 CPU 的两项输出。"""
    import torch

    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise AssertionError("expected output and final state")
    for got, expected in zip(out, ref):
        if got.shape != expected.shape or got.dtype != expected.dtype:
            raise AssertionError("output shape or dtype mismatch")
    decode = ref[0].shape[1] == 1
    if decode and not ref[0].l2norm:
        adjacent = torch.nextafter(ref[0], out[0])
        torch.testing.assert_close(out[0].float(), adjacent.float(), atol=4e-8, rtol=0., equal_nan=True)
        torch.testing.assert_close(out[1], ref[1], atol=4e-8, rtol=4e-8, equal_nan=True)
        return
    half = ref[0].dtype == torch.float16
    tol = .001 if half else .016
    torch.testing.assert_close(out[0], ref[0], atol=tol, rtol=tol, equal_nan=True)
    torch.testing.assert_close(out[1], ref[1], atol=.003 if half else tol, rtol=tol, equal_nan=True)
    if not decode:
        # 原 assert_normalized_error 分输出、末态分别做 FP64 归约。
        for got, expected in zip(out, ref):
            error, energy = torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
            for a, b in zip(got.flatten().split(1 << 20), expected.flatten().split(1 << 20)):
                a, b = a.double(), b.double()
                finite = torch.isfinite(a)
                # 上述 assert_close 已要求对应非有限元素一致。
                a, b = a.masked_fill(~finite, 0), b.masked_fill(~finite, 0)
                error += (a - b).square().sum()
                energy += (a.square() + b.square()).sum()
            if error > .001 * energy:
                raise AssertionError("normalized squared error exceeds 1e-3")

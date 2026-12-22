"""GLAFwdOp diagnostic only. Compare the FLA device oracle to a CPU FP32 recurrence.

No candidate selection, performance measurement or admission into the study queue.
"""
from itertools import accumulate

OP = "GLAFwdOp"
CPU_INPUTS = (6,)
CASES = {
    f"{label}-{kind}": dict(
        shape=[b, s, h, d], state_shape=[len(lengths) if lengths else b, h, d, d],
        dtype=kind, initial=initial, packed=bool(lengths), lengths=lengths,
        cpu_offsets=cpu_offsets, scale=scale if scale is not None else d ** -0.5,
    )
    for label, b, s, h, d, kind, initial, lengths, cpu_offsets, scale in (
        ("prefill-2k", 2, 2048, 4, 64, "bfloat16", False, None, False, None),
        ("prefill-4k", 2, 4096, 4, 64, "bfloat16", True, None, False, None),
        ("prefill-8k", 2, 8192, 4, 64, "bfloat16", False, None, False, None),
        ("prefill-16k", 2, 16384, 4, 64, "bfloat16", True, None, False, None),
        ("varlen-4x1k", 1, 4096, 4, 64, "bfloat16", False, [1024]*4, True, None),
        ("varlen-ragged", 1, 4096, 16, 128, "float16", True, [1, 63, 1000, 3032], False, None),
        ("prefill-3000", 2, 3000, 4, 64, "bfloat16", False, None, False, .125),
        ("decode-b1-d64", 1, 1, 32, 64, "bfloat16", True, None, False, None),
        ("decode-b8-d128", 8, 1, 32, 128, "bfloat16", True, None, False, None),
        ("decode-first-token", 3, 1, 24, 128, "float16", False, None, False, None),
        ("gla-short-continuation", 1, 257, 16, 128, "bfloat16", True, None, False, None),
        ("gla-continue-b4", 4, 257, 16, 128, "bfloat16", True, None, False, None),
    )
}
SMOKE = ("decode-b1-d64-bfloat16", "gla-short-continuation-bfloat16")


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Call.materialize draws g and the optional initial state before GLAFwdCall
    # replaces g with fresh log gates. Skipping that first g would shift the stream.
    q, k, v, raw = (torch.randn(cfg["shape"], generator=gen, dtype=torch.float32).to(dtype)
                    for _ in range(4))
    initial = (torch.randn(cfg["state_shape"], generator=gen, dtype=torch.float32) * .1
               if cfg["initial"] else None)
    g = -torch.rand(raw.shape, generator=gen, dtype=torch.float32).to(dtype)
    cu = torch.tensor(list(accumulate(cfg["lengths"], initial=0)), dtype=torch.int64) if cfg["packed"] else None
    args = (q * .1, k * .1, v * .1, g, initial, cu, cu.clone() if cfg["cpu_offsets"] else None)

    # One state per dense batch item or packed sequence. Never carry across a boundary.
    query = args[0].float().mul_(cfg["scale"])
    key, value, decay = args[1].float(), args[2].float(), g.float().exp_()
    state = torch.zeros(cfg["state_shape"], dtype=torch.float32) if initial is None else initial.clone()
    output = torch.empty_like(v)
    bounds = cu.tolist() if cu is not None else [0, q.size(1)]
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        current = state[i:i+1] if cu is not None else state
        for t in range(start, stop):
            current.mul_(decay[:, t, :, :, None])
            current.addcmul_(key[:, t, :, :, None], value[:, t, :, None, :])
            output[:, t] = (query[:, t, :, None, :] @ current).squeeze(-2)
    return args, (output, state)


def oracle(case, q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
    """Call the same FLA entry as gla_inference_ref on the supplied device tensors."""
    from fla.ops.gla import chunk_gla, fused_recurrent_gla

    # FLA keys derived metadata by tensor identity. Each invocation owns its offsets.
    kwargs = dict(scale=CASES[case]["scale"], initial_state=initial_state, output_final_state=True,
                  cu_seqlens=None if cu_seqlens is None else cu_seqlens.clone())
    if q.shape[1] == 1:
        return fused_recurrent_gla(q, k, v, g, **kwargs)
    host = None if cu_seqlens_cpu is None else cu_seqlens_cpu.clone()
    return chunk_gla(q, k, v, g, cu_seqlens_cpu=host, **kwargs)


def check(out, ref):
    """Apply the manifest's inference_verification to both outputs after device transfer."""
    import torch

    y, final = out
    expected, state = ref
    if y.shape != expected.shape or y.dtype != expected.dtype:
        raise AssertionError("GLA output shape or dtype mismatch")
    if expected.shape[1] == 1:
        adjacent = torch.nextafter(expected, y)
        torch.testing.assert_close(y.float(), adjacent.float(), atol=3e-7, rtol=0, equal_nan=True)
        torch.testing.assert_close(final, state, atol=3e-7, rtol=3e-7, equal_nan=True)
        return
    tol = 1e-3 if expected.dtype == torch.float16 else 1.6e-2
    state_tol = .0025 if expected.dtype == torch.float16 else tol
    torch.testing.assert_close(y, expected, atol=tol, rtol=tol, equal_nan=True)
    torch.testing.assert_close(final, state, atol=state_tol, rtol=tol, equal_nan=True)

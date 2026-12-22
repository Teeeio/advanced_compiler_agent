"""Seven RoPEFwdOp cases from operators/RoPEFwdOp/perf/perf.json.

This historical positions/Q/K interface differs from today's single-X manifest.
The full trigonometric cache is constructor state. All position-dependent work
is inside each measured device call. The study transports only present tensors.
"""
OP = "RoPEFwdOp"
CASES = {
    f"{label}-{dtype}": dict(
        shape=[*pos, q], other_shape=[*pos, k] if k else [], dtype=dtype, backend="torch",
        head_size=head, rotary_dim=rot, is_neox_style=neox, max_position_embeddings=rows,
        base=base, position_dtype=index,
    )
    for label, pos, q, k, head, rot, neox, rows, base, index, types in (
        ("llama3-8b-decode-b64", [64], 4096, 1024, 128, 128, True, 8192, 500000., "int64", ("bfloat16",)),
        # Actual perf.json uses int64 for BOTH dtypes, unlike the later GPU mirror.
        ("llama3-8b-prefill-4k", [4096], 4096, 1024, 128, 128, True, 8192, 500000., "int64", ("bfloat16", "float16")),
        ("llama3-8b-b2-2k", [2, 2048], 4096, 1024, 128, 128, True, 8192, 500000., "int64", ("float32",)),
        ("gptj-6b-prefill", [2048], 4096, 4096, 256, 64, False, 2048, 10000., "int64", ("float16",)),
        ("gptj-6b-decode-b32", [32], 4096, 4096, 256, 64, False, 2048, 10000., "int64", ("float16",)),
        ("phi-2-query-only", [1000], 2560, None, 80, 32, True, 2048, 10000., "int32", ("bfloat16",)),
    )
    for dtype in types
}


def _tables(cfg):
    import torch

    # tilelang-mlir-ascend-950/examples/TileOPs/tileops/ops/rope/rope.py::_tables
    rd = cfg["rotary_dim"]
    inverse = 1.0 / (cfg["base"] ** (torch.arange(0, rd, 2, dtype=torch.float32, device="cpu") / rd))
    angles = torch.outer(torch.arange(cfg["max_position_embeddings"], dtype=torch.float32, device="cpu"), inverse)
    dtype = getattr(torch, cfg["dtype"])
    return angles.cos().to(dtype), angles.sin().to(dtype)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.randint(cfg["max_position_embeddings"], cfg["shape"][:-1],
                        dtype=getattr(torch, cfg["position_dtype"]), device="cpu", generator=gen)
    xs = tuple(torch.randn(shape, generator=gen, device="cpu", dtype=getattr(torch, cfg["dtype"]))
               for shape in (cfg["shape"], cfg["other_shape"]) if shape)
    c, s = (t[pos.flatten()].float().unsqueeze(1) for t in _tables(cfg))
    refs = []
    r = cfg["rotary_dim"]
    for x in xs:
        h = x.view(pos.numel(), -1, cfg["head_size"])
        prefix = h[..., :r].float()
        if cfg["is_neox_style"]:
            a, b = prefix.chunk(2, -1)
            rotated = torch.cat((a * c - b * s, b * c + a * s), -1)
        else:
            a, b = prefix[..., 0::2], prefix[..., 1::2]
            rotated = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
        refs.append(torch.cat((rotated.to(x.dtype), h[..., r:]), -1).view_as(x))
    return (pos, *xs), tuple(refs)


def variants(case):
    return {
        "torch_separate": "分别查找 cos 与 sin 缓存，Q 和 K 共用同一批位置",
        "torch_packed": "按行合并完整 cos 和 sin 缓存，每次调用只做一次位置查找",
    }


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    tables = _tables(cfg)
    if variant == "torch_packed":
        tables = (torch.cat(tables, dim=1),)
    r = cfg["rotary_dim"]
    axis = -2 if cfg["is_neox_style"] else -1
    pair = (2, r // 2) if axis == -2 else (r // 2, 2)

    def run(pos, *xs):
        nonlocal tables
        # Match the op's one-time transfer on the first untimed validation call.
        if tables[0].device != pos.device:
            tables = tuple(t.to(pos.device) for t in tables)
        idx = pos.flatten()
        rows = tuple(torch.index_select(t, 0, idx).float().unsqueeze(1) for t in tables)
        c, s = rows if variant == "torch_separate" else rows[0].chunk(2, dim=-1)
        result = []
        for x in xs:
            heads = x.view(idx.numel(), -1, cfg["head_size"])
            prefix = heads[..., :r].float().unflatten(-1, pair)
            a, b = prefix.unbind(axis)
            rotated = torch.stack((a * c - b * s, b * c + a * s), axis).flatten(-2).to(x.dtype)
            if r < cfg["head_size"]:
                rotated = torch.cat((rotated, heads[..., r:]), -1)
            result.append(rotated.view_as(x))
        return tuple(result)

    return run


def check(out, expected):
    import torch

    # tests/test_rope.py::_tolerances and the delivery's recorded max_abs_err.
    # precision/README.md calls this "rel_err", but actually uses max_abs_err.
    tol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[expected[0].dtype]
    for actual, ref in zip(out, expected, strict=True):
        if actual.shape != ref.shape:
            raise AssertionError("RoPE shape mismatch")
        for a, b in zip(actual.flatten().split(1 << 20), ref.flatten().split(1 << 20), strict=True):
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
            if (a.float() - b.float()).abs().max() > 1e-5:
                raise AssertionError("historical RoPE max_abs_err exceeds 1e-5")

"""MLA RoPE and paged FP8 cache writes, with the 950 workload's rotation bounds."""
if __package__:
    from .kv_write_fp8 import sample, scatter, slot_mapping, variants
else:
    from kv_write_fp8 import sample, scatter, slot_mapping, variants

OP = "MLAKVCacheWriteFwdOp"
CASES = {
    f"{label}-{kind}-float8_e4m3fn-{table}": dict(
        shape=[sum(lengths), 512], other_shape=[sum(lengths), 64], cache_shape=[pages, size, 576],
        dtype=kind, cache_dtype="float8_e4m3fn", table=table, layout=layout, lengths=lengths,
        positions=positions, backend="torch",
    )
    for label, kind, table, layout, lengths, pages, size, positions in (
        ("ds-v3-fp8-rope", "bfloat16", "float32", "interleaved", [1024]*4, 2048, 64, 163840),
        ("odd-tokens-neox-fp8", "float16", "float16", "neox", [3, 4], 5, 7, 64),
    )
}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    dtype = getattr(torch, cfg["dtype"])
    kv = sample(seed, "MLAKVCacheWriteCall:kv_c", cfg["shape"]).to(dtype)
    pe = sample(seed, "MLAKVCacheWriteCall:k_pe", cfg["other_shape"]).to(dtype)
    cache = sample(seed, "MLAKVCacheWriteCall:kv_cache", cfg["cache_shape"]).to(torch.float8_e4m3fn)
    slots = slot_mapping(OP, *cache.shape[:2], len(kv))
    scale = torch.tensor([.75], dtype=torch.float32)
    positions = torch.cat([torch.arange(n, dtype=torch.int64) for n in cfg["lengths"]])
    steps = torch.arange(0, 64, 2, dtype=torch.float64) / 64
    angles = torch.arange(cfg["positions"], dtype=torch.float64)[:, None] / (10000. ** steps)
    table = torch.cat([angles.cos(), angles.sin()], -1).to(getattr(torch, cfg["table"]))

    def join(a, b):
        if cfg["layout"] == "neox":
            return torch.cat((a, b), -1)
        return torch.stack((a, b), -1).flatten(1)

    def rotate(a, b, c, s):
        return join(a*c - b*s, b*c + a*s)

    x, y = pe.chunk(2, -1) if cfg["layout"] == "neox" else (pe[:, ::2], pe[:, 1::2])
    cos, sin = table[positions].chunk(2, -1)
    rotated = rotate(x.float(), y.float(), cos.float(), sin.float()).to(dtype)
    stored = (torch.cat((kv, rotated), -1).float() / scale[0]).clamp(-448., 448.)
    expected = cache.clone()
    expected.view(torch.uint8).view(-1, 576)[slots] = stored.to(cache.dtype).view(torch.uint8)

    # MLAKVCacheWriteWorkload.verification: only the rotated 64 columns allow
    # rounding. The BF16 x FP32 products can round, FP16 x FP16 is exact in FP32.
    a, b, c, s = x.double(), y.double(), cos.double(), sin.double()
    exact = rotate(a, b, c, s)
    slack = exact.abs()
    if table.dtype == torch.float32:
        slack += join((a*c).abs() + (b*s).abs(), (b*c).abs() + (a*s).abs())
    slack *= 2. ** -24

    def quantized(value):
        return (value.to(dtype).float() / scale[0]).clamp(-448., 448.).to(cache.dtype).float()

    def bound(value, direction):
        rounded = value.float()
        inside = rounded.double() > value if direction < 0 else rounded.double() < value
        outward = torch.nextafter(rounded, torch.full_like(rounded, direction))
        return quantized(torch.where(inside, outward, rounded))

    low, high = bound(exact - slack, -torch.inf), bound(exact + slack, torch.inf)
    alternate = quantized(rotate(x, y, cos, sin)) if table.dtype == dtype else None
    expected.rotation = slots, low, high, alternate
    return (kv, pe, cache, slots, scale, positions, table), expected


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    neox = CASES[case]["layout"] == "neox"

    def run(kv, pe, cache, slots, scale, positions, table):
        valid = (slots >= 0).nonzero().flatten()
        pos = positions.index_select(0, valid)
        c, s = table.index_select(0, pos).float().chunk(2, -1)
        values = pe.index_select(0, valid).float()
        if neox:
            a, b = values.chunk(2, -1)
            rotated = torch.cat((a*c - b*s, b*c + a*s), -1)
        else:
            a, b = values.view(-1, 32, 2).unbind(-1)
            rotated = torch.stack((a*c - b*s, b*c + a*s), -1).flatten(1)
        selected = torch.cat((kv.index_select(0, valid), rotated.to(pe.dtype)), -1)
        return scatter(variant, cache, slots.index_select(0, valid), selected, scale)

    return run


def check(out, expected):
    import torch

    if out.shape != expected.shape or out.dtype != expected.dtype:
        raise AssertionError("MLA FP8 cache layout mismatch")
    slots, low, high, alternate = expected.rotation
    raw = out.view(torch.uint8).view(-1, 576)
    different = raw != expected.view(torch.uint8).view(-1, 576)
    different[slots, 512:] = False
    if different.any():
        raise AssertionError("MLA changed a latent or untouched byte")
    values = raw[slots, 512:].view(out.dtype).float()
    valid = (low <= values) & (values <= high)
    if alternate is not None:
        valid |= values == alternate
    if not valid.all():
        raise AssertionError("MLA RoPE outside permitted rounding")

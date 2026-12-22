"""GQAPagedFwdOp。保留 E4M3FN 页池、每请求或全局缩放和原始查询精度。"""
import random
from itertools import accumulate
from zlib import crc32

if __package__:
    from .gqa_varlen_fp8 import attend, decode, reference, variants
    from .gqa_paged_long import _rope, check as check_16bit
else:
    from gqa_varlen_fp8 import attend, decode, reference, variants
    from gqa_paged_long import _rope, check as check_16bit


OP = "GQAPagedFwdOp"
FP8 = "float8_e4m3fn"
CASES = {
    f"{label}-{dtype}-{FP8}" + ("-bfloat16" if dtype == FP8 else ""): dict(
        shape=[len(queries) * width, page, 8, 128], other_shape=[sum(queries), h, 128],
        q_lens=queries, cache_lens=lengths, width=width, per_head=per_head, rotary=rotary,
        window=256 if rotary else -1, dtype=dtype, cache_dtype=FP8,
        out_dtype="bfloat16" if dtype == FP8 else dtype, backend="torch",
    )
    for label, queries, lengths, page, width, h, per_head, rotary, types in (
        ("llama-8b-fp8kv-decode", [1]*32, [4096]*32, 64, 64, 32, False, 0, ("float16", "bfloat16")),
        ("llama-70b-fp8kv-p16", [1]*8, [4096]*8, 16, 256, 64, False, 0, ("bfloat16",)),
        ("llama-8b-fp8kv-prefill", [512]*8, [4096]*8, 64, 72, 32, False, 0, ("float16", "bfloat16")),
        ("llama-8b-fp8-decode", [1]*32, [4096]*32, 64, 64, 32, True, 0, (FP8,)),
        ("llama-8b-fp8-prefill", [512]*8, [4096]*8, 64, 72, 32, True, 0, (FP8,)),
        ("qwen3-fp8-ragged-odd", [1000]+[1]*7+[0], [4099]*9, 48, 86, 32, False, 0, (FP8,)),
        ("qwen-fp8kv-ragged-rope", [257, 1, 0, 31], [1025, 513, 0, 127], 48, 22, 32, True, 64, ("bfloat16",)),
    )
    for dtype in types
}


def _scale(shape, gen):
    import torch

    low = torch.rand(shape, generator=gen) * .3 + .5
    return torch.where(torch.rand(shape, generator=gen) < .5, low, 1. / low)


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    np, page, hk, d = cfg["shape"]
    _, h, _ = cfg["other_shape"]
    batch = len(cfg["q_lens"])
    per_head = (batch, hk)
    scale_shape = per_head if cfg["per_head"] else (1,)
    dtype, out_dtype = getattr(torch, cfg["dtype"]), getattr(torch, cfg["out_dtype"])
    fp8 = dtype == torch.float8_e4m3fn
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # GQAPagedCall 先物化清单各槽，随后重采 FP8 操作数、缩放及旋转表。
    q = torch.randn(cfg["other_shape"], generator=gen).to(dtype)
    for _ in range(2):
        torch.randn(cfg["shape"], generator=gen)
    if fp8:
        torch.randn(per_head, generator=gen)
    for _ in range(2):
        torch.randn(scale_shape, generator=gen)
    if cfg["rotary"]:
        rope_shape = (max(cfg["cache_lens"]), cfg["rotary"] // 2)
        for _ in range(2):
            torch.randn(rope_shape, generator=gen)
    if fp8:
        q = (torch.randn(cfg["other_shape"], generator=gen) * 2.).to(dtype)
        sq = _scale(per_head, gen)
    k, v = (torch.randn(cfg["shape"], generator=gen).mul_(std).to(torch.float8_e4m3fn)
            for std in (2., .5))
    sk, sv = (_scale(scale_shape, gen) for _ in range(2))
    rng = random.Random(1235 ^ crc32(f"{OP}:page_table".encode()))
    table = torch.tensor(rng.sample(range(np), np), dtype=torch.int32).view(batch, cfg["width"])
    lengths = torch.tensor(cfg["cache_lens"], dtype=torch.int32)
    cu = torch.tensor(list(accumulate(cfg["q_lens"], initial=0)), dtype=torch.int32)
    args = (q, k, v, table, lengths, cu) + ((sq,) if fp8 else ()) + (sk, sv)
    if cfg["rotary"]:
        rng = torch.Generator().manual_seed(1235 ^ crc32(b"GQAPagedCall:rope"))
        angle = torch.rand(rope_shape, generator=rng) * (2 * torch.pi)
        cos, sin = angle.cos().to(out_dtype), angle.sin().to(out_dtype)
        args += (cos, sin)

    out = torch.empty(q.shape, dtype=out_dtype)
    for i, (n, length) in enumerate(zip(cfg["q_lens"], cfg["cache_lens"])):
        if not n:
            continue
        rows = slice(cu[i], cu[i + 1])
        ids = table[i, :(length + page - 1) // page].long()
        x = q[rows].float()
        if fp8:
            x = x * sq[i].repeat_interleave(h // hk)[:, None]
        # 部分 CPU 版本缺少 FP8 高级索引。按字节取页，再用 PyTorch 原生 FP8 转换。
        key, value = (t.view(torch.uint8)[ids].flatten(0, 1)[:length].view(torch.float8_e4m3fn).float()
                      * (scale[i, :, None] if cfg["per_head"] else scale)
                      for t, scale in ((k, sk), (v, sv)))
        if cfg["rotary"]:
            x = _rope(x, cos[length - n:length], sin[length - n:length])
            key = _rope(key, cos[:length], sin[:length])
        out[rows] = reference(x, key, value, out_dtype, cfg["window"])
    out.rope = bool(cfg["rotary"])
    out.fp8_query = fp8
    return args, out


def build(case, variant):
    import torch

    if variant not in variants(case):
        raise ValueError(variant)
    cfg = CASES[case]
    _, page, hk, dim = cfg["shape"]
    h = cfg["other_shape"][1]
    dtype = getattr(torch, cfg["out_dtype"])

    def run(q, k, v, table, lengths, cu, *extra):
        if cfg["dtype"] == FP8:
            sq, *extra = extra
            q = decode(q)
        sk, sv, *rope = extra
        results = []
        for i, (n, length) in enumerate(zip(cfg["q_lens"], cfg["cache_lens"])):
            if not n:
                continue
            qids = cu[i:i + 1] + torch.arange(n, device=q.device, dtype=torch.int32)
            pos = lengths[i:i + 1] + qids - cu[i + 1:i + 2]
            x = q.index_select(0, qids).float()
            if cfg["dtype"] == FP8:
                x = x * sq[i].repeat_interleave(h // hk)[:, None]
            ids = table[i, :(length + page - 1) // page]
            key, value = (
                decode(t.view(torch.uint8).index_select(0, ids).view(-1, hk, dim)[:length].view(torch.float8_e4m3fn))
                * (scale[i, :, None] if cfg["per_head"] else scale)
                for t, scale in ((k, sk), (v, sv))
            )
            if rope:
                cos, sin = rope
                x = _rope(x, cos.index_select(0, pos), sin.index_select(0, pos))
                key = _rope(key, cos[:length], sin[:length])
            results.append(attend(x, key, value, pos, variant, dtype, cfg["window"]))
        return torch.cat(results)

    return run


def check(out, expected):
    import torch

    if expected.fp8_query:
        torch.testing.assert_close(out, expected, atol=2**-4, rtol=2**-4, equal_nan=True)
    else:
        check_16bit(out, expected)

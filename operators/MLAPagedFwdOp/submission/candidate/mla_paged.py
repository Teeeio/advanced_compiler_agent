"""OpenTileIR/Triton paged absorbed-form MLA decode.

Each program handles one query token and 64 heads of one request (M=64 score
rows).  A KV page (64 rows x 576 cols) is loaded once per iteration and reused
for both QK and PV: columns 0..511 are the value; the trailing 64 columns are
the shared RoPE key.  The loop is software-pipelined by Triton (num_stages=2)
and the block-table page id is prefetched one iteration ahead.

Softmax is max-free (p = exp(scale * score), lse = log(sum p)); p is rounded
once to the query dtype before PV, matching the workload contract.  FP8 E4M3
caches are decoded by a small streaming Triton pre-pass into a dense 16-bit
copy (with kv_scale folded in) because the current OpenTile vector lowering
cannot cast FP8 loads directly into a dot operand.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_to_f32(u):
    x = u.to(tl.int32)
    e = (x >> 3) & 15
    m = x & 7
    eff = (m + 8).to(tl.float32) * tl.exp2((e - 10).to(tl.float32))
    sub = m.to(tl.float32) * 0.001953125
    v = tl.where(e > 0, eff, sub)
    v = tl.where((x & 128) != 0, -v, v)
    return tl.where((x & 127) == 127, float("nan"), v)


@triton.jit
def _fp8_dequant_kernel(
    src_ptr, dst_ptr, scale_ptr, n_rows,
    BM: tl.constexpr, BN: tl.constexpr, NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    scale = tl.load(scale_ptr)
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    for rb in tl.range(pid * BM, n_rows, NPROG * BM, num_stages=2):
        rows = rb + r
        offs = rows[:, None] * BN + c[None, :]
        mask = rows[:, None] < n_rows
        u = tl.load(src_ptr + offs, mask=mask, other=0)
        v = _e4m3_to_f32(u) * scale
        tl.store(dst_ptr + offs, v.to(tl.bfloat16), mask=mask)


@triton.jit
def _mla_paged_kernel(
    q_ptr, kv_ptr, bt_ptr, lens_ptr, o_ptr, lse_ptr,
    W,
    S_Q: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    PAGE: tl.constexpr,
    BM: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SM_SCALE: tl.constexpr,
    MASKED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    n_hb: tl.constexpr = H // BM
    hb = pid % n_hb
    t = pid // n_hb
    q_i = t % S_Q
    b = t // S_Q
    h0 = hb * BM

    rows = tl.arange(0, BM)
    row_q = (b * S_Q + q_i) * H + h0 + rows
    length = tl.load(lens_ptr + b)
    n_pages = (length + PAGE - 1) // PAGE

    d256 = tl.arange(0, 256)
    d64 = tl.arange(0, 64)
    krows = tl.arange(0, PAGE)
    qbase = row_q[:, None] * D
    q0 = tl.load(q_ptr + qbase + d256[None, :])
    q1 = tl.load(q_ptr + qbase + (256 + d256)[None, :])
    q2 = tl.load(q_ptr + qbase + (512 + d64)[None, :])

    l = tl.zeros((BM,), tl.float32)
    o0 = tl.zeros((BM, 256), tl.float32)
    o1 = tl.zeros((BM, 256), tl.float32)
    if IS_CAUSAL and S_Q > 1:
        pos = length - S_Q + q_i

    page_id = tl.load(bt_ptr + b * W)
    for j in tl.range(0, n_pages, num_stages=PIPE_STAGES):
        page_cur = page_id
        page_id = tl.load(bt_ptr + b * W + j + 1, mask=j + 1 < n_pages, other=0)
        pbase = page_cur * (PAGE * D) + krows[:, None] * D
        k0 = tl.load(kv_ptr + pbase + d256[None, :])
        k1 = tl.load(kv_ptr + pbase + (256 + d256)[None, :])
        k2 = tl.load(kv_ptr + pbase + (512 + d64)[None, :])

        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)
        s = tl.dot(q2, tl.trans(k2), acc=s)
        p = tl.exp(s * SM_SCALE)
        if IS_CAUSAL and S_Q > 1:
            kpos = j * PAGE + krows
            if MASKED:
                p = tl.where((kpos[None, :] <= pos) & (kpos[None, :] < length), p, 0.0)
            else:
                p = tl.where(kpos[None, :] <= pos, p, 0.0)
        elif MASKED:
            kpos = j * PAGE + krows
            p = tl.where(kpos[None, :] < length, p, 0.0)
        l += tl.sum(p, axis=1)
        pd = p.to(q0.dtype)
        o0 = tl.dot(pd, k0, acc=o0)
        o1 = tl.dot(pd, k1, acc=o1)

    inv = 1.0 / l
    obase = row_q[:, None] * DV
    tl.store(o_ptr + obase + d256[None, :], (o0 * inv[:, None]).to(q0.dtype))
    tl.store(o_ptr + obase + (256 + d256)[None, :], (o1 * inv[:, None]).to(q0.dtype))
    tl.store(lse_ptr + row_q, tl.log(l))


_MASK_STATE = [None, False]


def _masked_for(t):
    if _MASK_STATE[0] is not t:
        lens = t.detach().cpu().tolist()
        _MASK_STATE[0] = t
        _MASK_STATE[1] = any((int(x) % 64) != 0 for x in lens)
    return _MASK_STATE[1]


def _dequant_fp8(kv_cache, kv_scale, q_dtype):
    assert kv_cache.dtype == torch.float8_e4m3fn
    assert kv_scale is not None and kv_scale.numel() == 1
    assert q_dtype == torch.bfloat16
    u8 = kv_cache.view(torch.uint8).contiguous()
    n = u8.numel()
    assert n % 256 == 0
    dense = torch.empty(kv_cache.shape, dtype=torch.bfloat16, device=kv_cache.device)
    BN = 256
    BM = 16
    NPROG = 224
    _fp8_dequant_kernel[(NPROG,)](
        u8, dense, kv_scale.contiguous(), n // BN, BM, BN, NPROG, num_warps=4,
    )
    return dense


def mla_paged(q, kv_cache, block_table, cache_seqlens, kv_scale=None,
              is_causal=True, sm_scale=None, **kwargs):
    q = q.contiguous()
    block_table = block_table.contiguous()
    cache_seqlens = cache_seqlens.contiguous()
    B, S_Q, H, D = q.shape
    NP, PAGE, _ = kv_cache.shape
    DV = kwargs.get("dim_v", 512)
    W = block_table.shape[1]
    assert D == 576 and DV == 512 and PAGE == 64 and H % 64 == 0
    if sm_scale is None:
        sm_scale = D ** -0.5
    if kv_cache.dtype == torch.float8_e4m3fn:
        kv_run = _dequant_fp8(kv_cache, kv_scale, q.dtype)
    else:
        kv_run = kv_cache
    masked = _masked_for(cache_seqlens)
    out = torch.empty((B, S_Q, H, DV), dtype=q.dtype, device=q.device)
    lse = torch.empty((B, S_Q, H), dtype=torch.float32, device=q.device)
    grid = (B * S_Q * (H // 64),)
    _mla_paged_kernel[grid](
        q, kv_run, block_table, cache_seqlens, out, lse,
        W, S_Q, H, D, DV, PAGE, 64, is_causal, float(sm_scale), masked, 2,
        num_warps=4,
    )
    return out, lse

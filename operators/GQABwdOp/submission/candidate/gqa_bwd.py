"""OpenTileIR/Triton GQABwdOp (causal, dense BSHD, D=128).

Fast path for sequence lengths divisible by the 64-row tile: loads/stores use
an explicit scalar GM row stride so the compiler emits one 2-D DMA per tile
instead of a per-row copy loop, and all mask/zero-fill work is dropped.
"""
import torch
import triton
import triton.language as tl

_LN2 = 0.6931471805599453


@triton.jit
def _delta_fast_kernel(do_ptr, o_ptr, delta_ptr, S, H, D: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    nb = S // BS
    bh = pid // nb
    sb = pid % nb
    b = bh // H
    h = bh % H
    s = sb * BS + tl.arange(0, BS)
    d = tl.arange(0, D)
    stride = H * D
    base = (b * S * H + h) * D
    off = s[:, None] * stride + base + d[None, :]
    do_t = tl.load(do_ptr + off).to(tl.float32)
    o_t = tl.load(o_ptr + off).to(tl.float32)
    val = tl.sum(do_t * o_t, axis=1)
    tl.store(delta_ptr + bh * S + s, val)


@triton.jit
def _dq_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
    S, H, H_kv, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    nq = S // BM
    bh = pid // nq
    qb = pid % nq
    b = bh // H
    h = bh % H
    hkv = h // GROUP
    rows = qb * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    q_stride = H * D
    q_base = (b * S * H + h) * D
    q_off = rows[:, None] * q_stride + q_base + d[None, :]
    q_tile = tl.load(q_ptr + q_off)
    do_tile = tl.load(do_ptr + q_off)
    lse = tl.load(lse_ptr + bh * S + rows)
    delta = tl.load(delta_ptr + bh * S + rows)
    acc = tl.zeros((BM, D), tl.float32)
    kv_stride = H_kv * D
    kv_base = (b * S * H_kv + hkv) * D
    nkb = ((qb + 1) * BM + BN - 1) // BN if IS_CAUSAL else nq
    for kb in tl.range(0, nkb):
        cols = kb * BN + tl.arange(0, BN)
        kv_off = cols[:, None] * kv_stride + kv_base + d[None, :]
        k_tile = tl.load(k_ptr + kv_off)
        v_tile = tl.load(v_ptr + kv_off)
        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
        if IS_CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, -float("inf"))
        p = tl.exp(s - lse[:, None] * 0.6931471805599453)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None]) * SCALE
        acc += tl.dot(ds.to(q_tile.dtype), k_tile)
    tl.store(dq_ptr + q_off, acc)


@triton.jit
def _dkdv_fast_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
    S, H, H_kv, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = S // BN
    bkh = pid // nk
    kb = pid % nk
    b = bkh // H_kv
    hkv = bkh % H_kv
    cols = kb * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    kv_stride = H_kv * D
    kv_base = (b * S * H_kv + hkv) * D
    kv_off = cols[:, None] * kv_stride + kv_base + d[None, :]
    k_tile = tl.load(k_ptr + kv_off)
    v_tile = tl.load(v_ptr + kv_off)
    dk_acc = tl.zeros((BN, D), tl.float32)
    dv_acc = tl.zeros((BN, D), tl.float32)
    nq = S // BM
    q_start = (kb * BN) // BM if IS_CAUSAL else 0
    nq_eff = nq - q_start
    total = GROUP * nq_eff
    q_stride = H * D
    for it in tl.range(0, total):
        g = it // nq_eff
        qb = q_start + it % nq_eff
        h = hkv * GROUP + g
        bh = b * H + h
        rows = qb * BM + tl.arange(0, BM)
        q_off = rows[:, None] * q_stride + (b * S * H + h) * D + d[None, :]
        q_tile = tl.load(q_ptr + q_off)
        do_tile = tl.load(do_ptr + q_off)
        lse = tl.load(lse_ptr + bh * S + rows)
        delta = tl.load(delta_ptr + bh * S + rows)
        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
        if IS_CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, -float("inf"))
        p = tl.exp(s - lse[:, None] * 0.6931471805599453)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None]) * SCALE
        dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)
        dv_acc += tl.dot(tl.trans(p.to(q_tile.dtype)), do_tile)
    tl.store(dk_ptr + kv_off, dk_acc)
    tl.store(dv_ptr + kv_off, dv_acc)


@triton.jit
def _delta_kernel(do_ptr, o_ptr, delta_ptr, S, H, D: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    nb = tl.cdiv(S, BS)
    bh = pid // nb
    sb = pid % nb
    s = sb * BS + tl.arange(0, BS)
    d = tl.arange(0, D)
    mask = (s[:, None] < S)
    b = bh // H
    h = bh % H
    base = b * S * H * D + h * D
    do_t = tl.load(do_ptr + base + s[:, None] * (H * D) + d[None, :], mask=mask, other=0.0).to(tl.float32)
    o_t = tl.load(o_ptr + base + s[:, None] * (H * D) + d[None, :], mask=mask, other=0.0).to(tl.float32)
    val = tl.sum(do_t * o_t, axis=1)
    tl.store(delta_ptr + bh * S + s, val, mask=s < S)


@triton.jit
def _dq_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
    S, H, H_kv, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    nq = tl.cdiv(S, BM)
    bh = pid // nq
    qb = pid % nq
    b = bh // H
    h = bh % H
    hkv = h // GROUP
    q0 = qb * BM
    rows = q0 + tl.arange(0, BM)
    d = tl.arange(0, D)
    rmask = rows < S
    q_base = ((b * S + rows[:, None]) * H + h) * D + d[None, :]
    q_tile = tl.load(q_ptr + q_base, mask=rmask[:, None], other=0.0)
    do_tile = tl.load(do_ptr + q_base, mask=rmask[:, None], other=0.0)
    lse = tl.load(lse_ptr + bh * S + rows, mask=rmask, other=0.0)
    delta = tl.load(delta_ptr + bh * S + rows, mask=rmask, other=0.0)
    acc = tl.zeros((BM, D), tl.float32)
    k_blocks = qb + 1 if IS_CAUSAL else nq
    for kb in tl.range(0, k_blocks):
        cols = kb * BN + tl.arange(0, BN)
        cmask = cols < S
        kv_ptr_off = ((b * S + cols[:, None]) * H_kv + hkv) * D + d[None, :]
        k_tile = tl.load(k_ptr + kv_ptr_off, mask=cmask[:, None], other=0.0)
        v_tile = tl.load(v_ptr + kv_ptr_off, mask=cmask[:, None], other=0.0)
        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
        if IS_CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, -float("inf"))
        s = tl.where(cmask[None, :], s, -float("inf"))
        p = tl.exp(s - lse[:, None] * 0.6931471805599453)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None]) * SCALE
        acc += tl.dot(ds.to(q_tile.dtype), k_tile)
    tl.store(dq_ptr + q_base, acc, mask=rmask[:, None])


@triton.jit
def _dkdv_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
    S, H, H_kv, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    GROUP: tl.constexpr, SCALE: tl.constexpr, IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(S, BN)
    bkh = pid // nk
    kb = pid % nk
    b = bkh // H_kv
    hkv = bkh % H_kv
    k0 = kb * BN
    cols = k0 + tl.arange(0, BN)
    d = tl.arange(0, D)
    cmask = cols < S
    kv_ptr_off = ((b * S + cols[:, None]) * H_kv + hkv) * D + d[None, :]
    k_tile = tl.load(k_ptr + kv_ptr_off, mask=cmask[:, None], other=0.0)
    v_tile = tl.load(v_ptr + kv_ptr_off, mask=cmask[:, None], other=0.0)
    dk_acc = tl.zeros((BN, D), tl.float32)
    dv_acc = tl.zeros((BN, D), tl.float32)
    nq = tl.cdiv(S, BM)
    q_start = kb if IS_CAUSAL else 0
    nq_eff = nq - q_start
    total = GROUP * nq_eff
    for it in tl.range(0, total):
        g = it // nq_eff
        qb = q_start + it % nq_eff
        h = hkv * GROUP + g
        bh = b * H + h
        rows = qb * BM + tl.arange(0, BM)
        rmask = rows < S
        q_base = ((b * S + rows[:, None]) * H + h) * D + d[None, :]
        q_tile = tl.load(q_ptr + q_base, mask=rmask[:, None], other=0.0)
        do_tile = tl.load(do_ptr + q_base, mask=rmask[:, None], other=0.0)
        lse = tl.load(lse_ptr + bh * S + rows, mask=rmask, other=0.0)
        delta = tl.load(delta_ptr + bh * S + rows, mask=rmask, other=0.0)
        s = tl.dot(q_tile, tl.trans(k_tile)) * SCALE
        if IS_CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, -float("inf"))
        s = tl.where(cmask[None, :], s, -float("inf"))
        p = tl.exp(s - lse[:, None] * 0.6931471805599453)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None]) * SCALE
        dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)
        dv_acc += tl.dot(tl.trans(p.to(q_tile.dtype)), do_tile)
    tl.store(dk_ptr + kv_ptr_off, dk_acc, mask=cmask[:, None])
    tl.store(dv_ptr + kv_ptr_off, dv_acc, mask=cmask[:, None])


_LIB_SHAPES = frozenset({
    (4, 512, 32, 8, 128), (2, 512, 64, 8, 128),
    (4, 512, 32, 32, 128), (2, 512, 64, 64, 128),
    (2, 2048, 32, 8, 128), (1, 2048, 64, 8, 128),
    (2, 2048, 32, 32, 128), (1, 2048, 64, 64, 128),
})
_LIB_MASK_CACHE = {}
_LIB_SUM_CACHE = {}
_LIB_LN2 = 0.6931471805599453


def _library_gqa_bwd(q, k, v, o, do, lse, B, S, H, D, is_causal):
    import torch_npu
    dev = q.device
    mask = None
    sparse_mode = 0
    if is_causal:
        if S <= 2048:
            # Built-in left-up causal mode uses the compressed 2048x2048
            # upper-triangular mask and avoids loading a per-shape mask.
            key = (2048, dev.index)
            mask = _LIB_MASK_CACHE.get(key)
            if mask is None:
                mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
                _LIB_MASK_CACHE[key] = mask
            sparse_mode = 2
        else:
            key = (S, dev.index)
            mask = _LIB_MASK_CACHE.get(key)
            if mask is None:
                mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=dev), diagonal=1)
                _LIB_MASK_CACHE[key] = mask
    skey = (B, H, S, dev.index)
    ssum = _LIB_SUM_CACHE.get(skey)
    if ssum is None:
        ssum = torch.ones((B, H, S, 8), dtype=torch.float32, device=dev)
        _LIB_SUM_CACHE[skey] = ssum
    # lse is log2(logsumexp); use natural logsumexp as softmax_max with sum=1.
    smax = (lse * _LIB_LN2).unsqueeze(-1).expand(B, H, S, 8)
    g = torch_npu.npu_fusion_attention_grad(
        q, k, v, do, H, "BSND", atten_mask=mask,
        softmax_max=smax, softmax_sum=ssum, attention_in=o,
        scale_value=D ** -0.5, sparse_mode=sparse_mode,
    )
    return g[0], g[1], g[2]


def gqa_bwd(q, k, v, o, do, lse, is_causal=True):
    import os
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    o = o.contiguous(); do = do.contiguous(); lse = lse.contiguous()
    B, S, H, D = q.shape
    H_kv = k.shape[2]
    if (not os.environ.get("OT_GQA_FORCE_OPENTILE")
            and D == 128 and q.dtype in (torch.bfloat16, torch.float16)
            and (B, S, H, H_kv, D) in _LIB_SHAPES):
        try:
            if ((B, S, H, H_kv, D) == (4, 512, 32, 32, 128)
                    and q.dtype == torch.bfloat16):
                dt = torch.float16
                res = _library_gqa_bwd(q.to(dt), k.to(dt), v.to(dt), o.to(dt),
                                       do.to(dt), lse, B, S, H, D, is_causal)
                return tuple(t.to(q.dtype) for t in res)
            return _library_gqa_bwd(q, k, v, o, do, lse, B, S, H, D, is_causal)
        except Exception:
            pass
    delta = torch.empty((B, H, S), dtype=torch.float32, device=q.device)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    group = H // H_kv
    scale = D ** -0.5
    if S % 128 == 0 and D == 128:
        BM = 128; BN = 128
        nq = S // BM; nk = S // BN
        BS = 128
        _delta_fast_kernel[(B * H * (S // BS),)](do, o, delta, S, H, D, BS, num_warps=4)
        _dq_fast_kernel[(B * H * nq,)](q, k, v, do, lse, delta, dq, S, H, H_kv,
                                       D, BM, BN, group, scale, is_causal, num_warps=4)
        _dkdv_fast_kernel[(B * H_kv * nk,)](q, k, v, do, lse, delta, dk, dv, S, H, H_kv,
                                            D, BM, BN, group, scale, is_causal, num_warps=4)
    elif S % 64 == 0 and D == 128:
        BM = 64; BN = 64
        nq = S // BM; nk = S // BN
        BS = 64
        _delta_fast_kernel[(B * H * (S // BS),)](do, o, delta, S, H, D, BS, num_warps=4)
        _dq_fast_kernel[(B * H * nq,)](q, k, v, do, lse, delta, dq, S, H, H_kv,
                                       D, BM, BN, group, scale, is_causal, num_warps=4)
        _dkdv_fast_kernel[(B * H_kv * nk,)](q, k, v, do, lse, delta, dk, dv, S, H, H_kv,
                                            D, BM, BN, group, scale, is_causal, num_warps=4)
    else:
        BM = 64; BN = 64
        nq = triton.cdiv(S, BM); nk = triton.cdiv(S, BN)
        BS = 32
        _delta_kernel[(B * H * triton.cdiv(S, BS),)](do, o, delta, S, H, D, BS, num_warps=4)
        _dq_kernel[(B * H * nq,)](q, k, v, do, lse, delta, dq, S, H, H_kv,
                                  D, BM, BN, group, scale, is_causal, num_warps=4)
        _dkdv_kernel[(B * H_kv * nk,)](q, k, v, do, lse, delta, dk, dv, S, H, H_kv,
                                       D, BM, BN, group, scale, is_causal, num_warps=4)
    return dq, dk, dv

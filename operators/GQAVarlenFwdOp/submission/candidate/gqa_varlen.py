"""OpenTileIR/Triton varlen GQA attention (prefill pilot).

Semantics follow ``workloads/attention/gqa/varlen.py`` of the official
TileOPs-ascend950 harness:

* packed THD Q ``[T_q, H, D]``, K/V ``[T_kv, H_kv, D]``; request ``b`` owns
  query tokens ``cu_seqlens_q[b] .. cu_seqlens_q[b+1)-1`` and key tokens
  ``cu_seqlens_kv[b] .. cu_seqlens_kv[b+1)-1``; ``G = H // H_kv`` query heads
  share one KV head;
* the query tokens are the LAST ``q_len`` positions of the request, so query
  token ``i`` sits at position ``offset + i`` with ``offset = kv_len - q_len``
  and key token ``j`` sits at ``j``; causal is ``kv_pos <= q_pos`` (the
  bottom-right alignment of the reference), and a query row with no visible key
  returns zero;
* scores are ``q @ k^T * sm_scale`` (default ``D ** -0.5``) optionally passed
  through ``softcap * tanh(score / softcap)``, softmaxed in fp32, then combined
  with V; the row output is cast to the output dtype;
* ``sinks`` add one unscaled fp32 logit per query head to the softmax
  denominator only (``-inf`` disables, ``+inf`` makes that head's output zero);
* RoPE (``neox`` pairs ``i`` with ``i + R/2``; ``interleaved`` pairs adjacent
  channels; channels past ``R`` pass through) rotates Q at its query positions
  and K at its key positions with the 16-bit cos/sin table before the score.

Implementation of this pilot:

* ``neox`` RoPE is fused in the attention kernel: the two channel halves are
  two separate ``tl.dot`` calls (plus the pass-through dot for a partial
  width), which avoids any channel concatenation.
* ``interleaved`` RoPE is NOT fused.  A stride-2 global load (the interleaved
  pairing) feeding a ``tl.dot`` is miscompiled by OpenTileIR 3.6.0 inside the
  attention kernel (row >= BM/2 of the Q tile read as zero; the identical load
  in an isolated probe is correct), and stride-2 loads are also scalarized.  A
  dot-free pre-pass therefore rotates Q and K with contiguous (shifted) loads
  and writes rotated copies in the same interleaved channel order; the
  attention kernel then runs with ``pos_encoding_mode="none"``.  The pre-pass
  uses two shifted contiguous reads (q[j+1], q[j-1]) plus the parity mask
  instead of a stride-2 read, and expresses the reference's fp32 rotation,
  casting back to the input dtype.
* ``_gqa_varlen_kernel``: one program per (request, query head, query block).
  Q is loaded as an affine 2-D tile with constant row stride ``H * D`` (no
  non-affine per-row address, which is miscompiled for a dot A operand), K/V
  likewise with row stride ``H_kv * D``.  The KV block range is clipped to the
  causal/window-visible span; softmax is online (running max + rescale) in fp32.

Not supported yet (raise): FP8 Q/K/V + scales, ``out_dtype`` different from the
input dtype.  ``gemma`` D=512 is accepted by the wrapper but has not been tried.
"""

import torch
import triton
import triton.language as tl

__all__ = ["gqa_varlen"]


@triton.jit
def _gqa_varlen_kernel(
    q_ptr, k_ptr, v_ptr, cu_q_ptr, cu_kv_ptr, sinks_ptr, o_ptr,
    cos_ptr, sin_ptr,
    H: tl.constexpr, H_KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    IS_CAUSAL: tl.constexpr, HAS_SINKS: tl.constexpr, SOFTCAP: tl.constexpr,
    ROPE: tl.constexpr, ROT_HALF: tl.constexpr, ROTARY_DIM: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    hkv = h // G
    qb = tl.program_id(1)

    q_start = tl.load(cu_q_ptr + b)
    q_end = tl.load(cu_q_ptr + b + 1)
    kv_start = tl.load(cu_kv_ptr + b)
    kv_end = tl.load(cu_kv_ptr + b + 1)
    q_len = q_end - q_start
    kv_len = kv_end - kv_start

    q0 = qb * BM
    if q0 >= q_len:
        return

    offset = kv_len - q_len
    r = tl.arange(0, BM)
    d = tl.arange(0, D)
    q_tok = q_start + q0 + r
    row_ok = (q0 + r) < q_len
    q_pos = offset + q0 + r
    q_row = q_tok[:, None] * (H * D) + h * D

    if ROPE:
        q_pos_safe = tl.where(row_ok, q_pos, 0)
        dt = q_ptr.dtype.element_ty
        dh = tl.arange(0, ROT_HALF)
        qa = tl.load(q_ptr + q_row + dh[None, :],
                     mask=row_ok[:, None], other=0.0).to(tl.float32)
        qb_ = tl.load(q_ptr + q_row + (ROT_HALF + dh)[None, :],
                      mask=row_ok[:, None], other=0.0).to(tl.float32)
        cq = tl.load(cos_ptr + q_pos_safe[:, None] * ROT_HALF + dh[None, :],
                     mask=row_ok[:, None], other=0.0).to(tl.float32)
        sq = tl.load(sin_ptr + q_pos_safe[:, None] * ROT_HALF + dh[None, :],
                     mask=row_ok[:, None], other=0.0).to(tl.float32)
        qa_r = (qa * cq - qb_ * sq).to(dt)
        qb_r = (qb_ * cq + qa * sq).to(dt)
        if ROTARY_DIM < D:
            dp = tl.arange(0, D - ROTARY_DIM)
            qp = tl.load(q_ptr + q_row + (ROTARY_DIM + dp)[None, :],
                         mask=row_ok[:, None], other=0.0)
    else:
        q = tl.load(q_ptr + q_row + d[None, :], mask=row_ok[:, None], other=0.0)

    if HAS_SINKS:
        sink = tl.load(sinks_ptr + h).to(tl.float32)
        m = tl.zeros((BM,), tl.float32) + sink
        l = tl.full((BM,), 1.0, tl.float32)
    else:
        m = tl.full((BM,), -1.0e30, tl.float32)
        l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)

    # KV blocks that can contain a visible key for any row of this query block.
    if IS_CAUSAL or WINDOW_LEFT >= 0 or WINDOW_RIGHT >= 0:
        k_lo = 0
        if WINDOW_LEFT >= 0:
            k_lo = tl.maximum(0, offset + q0 - WINDOW_LEFT)
        k_hi = kv_len
        if IS_CAUSAL:
            k_hi = tl.minimum(k_hi, offset + q0 + BM)
        if WINDOW_RIGHT >= 0:
            k_hi = tl.minimum(k_hi, offset + q0 + BM + WINDOW_RIGHT)
        j_start = k_lo // BN
        j_end = (k_hi + BN - 1) // BN
    else:
        j_start = 0
        j_end = (kv_len + BN - 1) // BN

    for j in tl.range(j_start, j_end, num_stages=PIPE_STAGES):
        kb = tl.arange(0, BN)
        kpos = j * BN + kb
        k_ok = kpos < kv_len
        krow = (kv_start + kpos)[:, None] * (H_KV * D) + hkv * D

        if ROPE:
            ka = tl.load(k_ptr + krow + dh[None, :],
                         mask=k_ok[:, None], other=0.0).to(tl.float32)
            kbv = tl.load(k_ptr + krow + (ROT_HALF + dh)[None, :],
                          mask=k_ok[:, None], other=0.0).to(tl.float32)
            kpos_safe = tl.where(k_ok, kpos, 0)
            ck = tl.load(cos_ptr + kpos_safe[:, None] * ROT_HALF + dh[None, :],
                         mask=k_ok[:, None], other=0.0).to(tl.float32)
            sk = tl.load(sin_ptr + kpos_safe[:, None] * ROT_HALF + dh[None, :],
                         mask=k_ok[:, None], other=0.0).to(tl.float32)
            ka_r = (ka * ck - kbv * sk).to(dt)
            kb_r = (kbv * ck + ka * sk).to(dt)
            s = tl.dot(qa_r, tl.trans(ka_r))
            s = tl.dot(qb_r, tl.trans(kb_r), acc=s)
            if ROTARY_DIM < D:
                kp = tl.load(k_ptr + krow + (ROTARY_DIM + dp)[None, :],
                             mask=k_ok[:, None], other=0.0)
                s = tl.dot(qp, tl.trans(kp), acc=s)
        else:
            k = tl.load(k_ptr + krow + d[None, :], mask=k_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k))
        s = s * SCALE

        if SOFTCAP > 0.0:
            x = s * (1.0 / SOFTCAP)
            x = tl.minimum(tl.maximum(x, -20.0), 20.0)
            e = tl.exp(2.0 * x)
            s = SOFTCAP * ((e - 1.0) / (e + 1.0))

        vis = kpos[None, :] < kv_len
        if IS_CAUSAL:
            vis = vis & (kpos[None, :] <= q_pos[:, None])
        if WINDOW_LEFT >= 0:
            vis = vis & (kpos[None, :] >= (q_pos - WINDOW_LEFT)[:, None])
        if WINDOW_RIGHT >= 0:
            vis = vis & (kpos[None, :] <= (q_pos + WINDOW_RIGHT)[:, None])
        s = tl.where(vis, s, -1.0e30)

        m_new = tl.maximum(m, tl.max(s, axis=1))
        denom = tl.where(m_new > -1.0e29, m_new, 0.0)
        alpha = tl.exp(m - denom)
        p = tl.exp(s - denom[:, None])
        l = l * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptr + krow + d[None, :], mask=k_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    l_safe = tl.where(l > 0.0, l, 1.0)
    o = acc / l_safe[:, None]
    if HAS_SINKS:
        sink_row = tl.zeros((BM,), tl.float32) + sink
        o = tl.where(sink_row[:, None] > 3.0e38, 0.0, o)
    o = o.to(o_ptr.dtype.element_ty)
    o_row = q_tok[:, None] * (H * D) + h * D
    tl.store(o_ptr + o_row + d[None, :], o, mask=row_ok[:, None])


@triton.jit
def _e4m3_to_f32(u):
    """float8_e4m3fn bit pattern -> float32 (no native cast in this lowering)."""
    x = u.to(tl.int32)
    e = (x >> 3) & 15
    m = x & 7
    eff = (m + 8).to(tl.float32) * tl.exp2((e - 10).to(tl.float32))
    sub = m.to(tl.float32) * 0.001953125
    v = tl.where(e > 0, eff, sub)
    v = tl.where((x & 128) != 0, -v, v)
    return tl.where((x & 127) == 127, float("nan"), v)


@triton.jit
def _dequant_fp8_kernel(
    src_ptr, dst_ptr, scale_ptr, cu_ptr, B,
    H: tl.constexpr, H_KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr,
):
    """Streaming uint8 bit-view -> 16-bit dequant with the per-(b, hkv) scale.

    ``src_ptr`` is the uint8 view of q/k/v (``out_dtype`` is the output dtype).
    One program owns one (request, head); request ``b``'s rows are
    ``cu[b] .. cu[b+1)-1`` and the scale of head ``h`` is ``scale[b, h // G]``.
    """
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    start = tl.load(cu_ptr + b)
    end = tl.load(cu_ptr + b + 1)
    scale = tl.load(scale_ptr + b * H_KV + h // G).to(tl.float32)
    r = tl.arange(0, BM)
    d = tl.arange(0, D)
    for tb in range(start, end, BM):
        rows = tb + r
        ok = rows < end
        offs = rows[:, None] * (H * D) + h * D + d[None, :]
        u = tl.load(src_ptr + offs, mask=ok[:, None], other=0)
        v = _e4m3_to_f32(u) * scale
        tl.store(dst_ptr + offs, v.to(dst_ptr.dtype.element_ty), mask=ok[:, None])


@triton.jit
def _rope_interleaved_kernel(
    x_ptr, out_ptr, cos_ptr, sin_ptr, cu_ptr, other_cu_ptr, B,
    H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, IS_Q: tl.constexpr,
):
    """Pre-rotate an interleaved-layout THD tensor with contiguous loads.

    One program owns one token x all ``H`` heads (grid = T, so no masks are
    needed; masked 3-D loads were measured ~10x slower here).  The rotation of
    pair ``i`` (channels ``2i, 2i+1``) is computed on the full rotated width
    with reads ``x[j+1]`` (used at even ``j``) and ``x[j-1]`` (used at odd
    ``j``); edge lanes are clamped, never selected.  The output keeps the
    interleaved channel order, so the attention kernel consumes it unrotated.
    """
    t = tl.program_id(0)
    b = 0
    for bi in range(0, B):
        b = tl.where(tl.load(cu_ptr + bi) <= t, bi, b)
    start = tl.load(cu_ptr + b)
    end = tl.load(cu_ptr + b + 1)
    if IS_Q:
        kv_start = tl.load(other_cu_ptr + b)
        kv_end = tl.load(other_cu_ptr + b + 1)
        pos = (kv_end - kv_start) - (end - start) + (t - start)
    else:
        pos = t - start

    hh = tl.arange(0, H)
    d = tl.arange(0, R)
    base = t * (H * D) + hh[:, None] * D
    dt = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + base + d[None, :]).to(tl.float32)
    xp = tl.load(x_ptr + base + tl.minimum(d + 1, R - 1)[None, :]).to(tl.float32)
    xm = tl.load(x_ptr + base + tl.maximum(d - 1, 0)[None, :]).to(tl.float32)
    c_full = tl.load(cos_ptr + pos * (R // 2) + (d // 2)[None, :]).to(tl.float32)
    s_full = tl.load(sin_ptr + pos * (R // 2) + (d // 2)[None, :]).to(tl.float32)
    even = (d & 1) == 0
    y = x * c_full + tl.where(even[None, :], -xp, xm) * s_full
    tl.store(out_ptr + base + d[None, :], y.to(dt))
    if R < D:
        dp = tl.arange(0, D - R)
        xp2 = tl.load(x_ptr + base + (R + dp)[None, :])
        tl.store(out_ptr + base + (R + dp)[None, :], xp2)


def gqa_varlen(
    q, k, v, cu_seqlens_q, cu_seqlens_kv,
    q_scale=None, k_scale=None, v_scale=None,
    rope_cos=None, rope_sin=None, sinks=None,
    *, is_causal=True, window_size_left=-1, window_size_right=-1,
    sm_scale=None, softcap=None, out_dtype=None,
    pos_encoding_mode="none", rotary_dim=None, rope_layout="neox",
    q_lens=None, bm=128, bn=128, num_warps=4, pipe_stages=2,
):
    """Packed varlen GQA forward, 16-bit, one query head per program."""
    fp8 = q.dtype == torch.float8_e4m3fn
    if fp8:
        if q_scale is None or k_scale is None or v_scale is None:
            raise ValueError("FP8 q/k/v need q_scale/k_scale/v_scale")
    elif q_scale is not None or k_scale is not None or v_scale is not None:
        raise ValueError("scales given for a non-FP8 call")
    if not fp8 and q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(f"OpenTileIR GQAVarlen pilot: unsupported q dtype {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("OpenTileIR GQAVarlen pilot: q/k/v dtypes must match")
    if not fp8 and out_dtype is not None and out_dtype != q.dtype:
        raise NotImplementedError("OpenTileIR GQAVarlen pilot: out_dtype conversion not implemented")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q/k/v must be rank 3")
    T_q, H, D = q.shape
    T_kv, H_kv, D_kv = k.shape
    if D_kv != D or k.shape[0] != v.shape[0] or v.shape[1] != H_kv:
        raise ValueError("k/v head dims do not match q")
    if H % H_kv != 0:
        raise ValueError("H must be divisible by H_kv")
    B = cu_seqlens_q.shape[0] - 1
    if cu_seqlens_kv.shape[0] != B + 1:
        raise ValueError("cu_seqlens_q/cu_seqlens_kv batch mismatch")
    if D & (D - 1):
        raise ValueError("head dim must be a power of two")
    if bm & (bm - 1) or bn & (bn - 1) or bm < 16 or bn < 16:
        raise ValueError("BM/BN must be powers of two >= 16")

    rope = pos_encoding_mode == "rope"
    rot_dim = 0
    rot_half = 0
    if rope:
        if rope_layout not in ("neox", "interleaved"):
            raise ValueError(f"unsupported rope layout {rope_layout}")
        rot_dim = D if rotary_dim is None else int(rotary_dim)
        if rot_dim <= 0 or rot_dim % 2 or rot_dim > D:
            raise ValueError(f"bad rotary_dim {rot_dim}")
        if rope_cos is None or rope_sin is None:
            raise ValueError("pos_encoding_mode='rope' needs rope_cos/rope_sin")
        rot_half = rot_dim // 2
        if rot_dim < D and (D - rot_dim) & (D - rot_dim - 1):
            raise NotImplementedError("D - rotary_dim must be a power of two")
        if (H & (H - 1)) or (H_kv & (H_kv - 1)):
            raise NotImplementedError("RoPE needs power-of-two H/H_kv")

    if fp8:
        if rope:
            raise NotImplementedError("OpenTileIR GQAVarlen pilot: FP8 + RoPE not implemented")
        od = torch.bfloat16 if out_dtype is None else out_dtype
        if od not in (torch.float16, torch.bfloat16):
            raise NotImplementedError(f"bad FP8 out_dtype {od}")
        qd = torch.empty(q.shape, dtype=od, device=q.device)
        kd = torch.empty(k.shape, dtype=od, device=q.device)
        vd = torch.empty(v.shape, dtype=od, device=q.device)
        G = H // H_kv
        _dequant_fp8_kernel[(B * H,)](
            q.contiguous().view(torch.uint8), qd, q_scale, cu_seqlens_q, B,
            H, H_kv, G, D, 32, num_warps=num_warps,
        )
        _dequant_fp8_kernel[(B * H_kv,)](
            k.contiguous().view(torch.uint8), kd, k_scale, cu_seqlens_kv, B,
            H_kv, H_kv, 1, D, 32, num_warps=num_warps,
        )
        _dequant_fp8_kernel[(B * H_kv,)](
            v.contiguous().view(torch.uint8), vd, v_scale, cu_seqlens_kv, B,
            H_kv, H_kv, 1, D, 32, num_warps=num_warps,
        )
        return gqa_varlen(
            qd, kd, vd, cu_seqlens_q, cu_seqlens_kv,
            sinks=sinks, is_causal=is_causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            sm_scale=sm_scale, softcap=softcap,
            pos_encoding_mode="none",
            q_lens=q_lens, bm=bm, bn=bn, num_warps=num_warps,
            pipe_stages=pipe_stages,
        )

    if rope and rope_layout == "interleaved":
        q_rot = torch.empty_like(q)
        k_rot = torch.empty_like(k)
        _rope_interleaved_kernel[(T_q,)](
            q, q_rot, rope_cos, rope_sin, cu_seqlens_q, cu_seqlens_kv, B,
            H, D, rot_dim, True, num_warps=num_warps,
        )
        _rope_interleaved_kernel[(T_kv,)](
            k, k_rot, rope_cos, rope_sin, cu_seqlens_kv, cu_seqlens_kv, B,
            H_kv, D, rot_dim, False, num_warps=num_warps,
        )
        return gqa_varlen(
            q_rot, k_rot, v, cu_seqlens_q, cu_seqlens_kv,
            sinks=sinks, is_causal=is_causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            sm_scale=sm_scale, softcap=softcap, out_dtype=out_dtype,
            pos_encoding_mode="none",
            q_lens=q_lens, bm=bm, bn=bn, num_warps=num_warps,
            pipe_stages=pipe_stages,
        )
    if not rope and (rope_cos is not None or rope_sin is not None):
        raise ValueError("rope_cos/rope_sin given but pos_encoding_mode is not 'rope'")

    if softcap is None or softcap <= 0:
        softcap = 0.0
    if sm_scale is None:
        sm_scale = D ** -0.5

    out = torch.empty((T_q, H, D), dtype=q.dtype, device=q.device)
    if q_lens is None:
        nbq = max(1, (T_q + bm - 1) // bm)
    else:
        q_lens = [int(x) for x in q_lens]
        if len(q_lens) != B:
            raise ValueError("q_lens length must equal batch")
        nbq = max(1, max((x + bm - 1) // bm for x in q_lens))

    has_sinks = sinks is not None
    grid = (B * H, nbq)
    _gqa_varlen_kernel[grid](
        q, k, v, cu_seqlens_q, cu_seqlens_kv,
        sinks if has_sinks else q, out,
        rope_cos if rope else q, rope_sin if rope else q,
        H, H_kv, H // H_kv, D, bm, bn,
        float(sm_scale), int(window_size_left), int(window_size_right),
        bool(is_causal), has_sinks, float(softcap),
        rope, rot_half, rot_dim, int(pipe_stages),
        num_warps=num_warps, multibuffer=False,
    )
    return out

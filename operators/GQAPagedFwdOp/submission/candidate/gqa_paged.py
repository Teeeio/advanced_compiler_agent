"""OpenTileIR/Triton paged GQA attention (decode-first pilot, round 2).

Semantics follow ``workloads/attention/gqa/paged.py`` of the official
TileOPs-ascend950 harness:

* packed Q ``[T_q, H, D]``; request ``b`` owns query tokens
  ``cu_seqlens_q[b] .. cu_seqlens_q[b+1)-1`` and they are the last
  ``q_lens[b]`` tokens of its cached sequence, so query token ``i`` sits at
  position ``cache_seqlens[b] - q_lens[b] + i``;
* rank-4 KV pages ``[NP, PS, H_kv, D]``; page ids come from
  ``page_table[b, :ceil(cache_len / PS)]``; rows of the last page past
  ``cache_len`` are stale and must be masked;
* ``H // H_kv`` query heads share one KV head; scores are
  ``q @ k^T * sm_scale`` (default ``D ** -0.5``), optionally
  ``softcap * tanh(score / softcap)``, masked by causal/window, softmaxed in
  fp32, then combined with V; a query row that sees no key returns zero;
* ``sinks`` add one logit per query head to the softmax denominator only
  (not scaled / not softcapped);
* ``rope`` rotates Q at its query positions and cached K at its cache
  positions with the 16-bit cos/sin table.  ``neox`` pairs channel i with
  i + R/2, ``interleaved`` pairs channel 2i with 2i+1; channels past the
  rotary width pass through;
* FP8 E4M3 Q and/or KV pages are dequantized by ``q_scale`` ([B, H_kv]),
  ``k_scale`` / ``v_scale`` ([1] or [B, H_kv]).  Every E4M3 value is exact in
  16 bits, so the pilot converts Q/K/V to the 16-bit compute dtype (float16
  when Q is FP8, else Q's dtype) and folds ``q_scale * k_scale`` into the
  score scale and ``v_scale`` into the output scale, exactly where the
  reference multiplies; the softmax stays fp32 and probabilities stay 16-bit.
  Output is ``out_dtype`` (bfloat16 when Q is FP8, else the compute dtype).

Two kernels:

* ``_gqa_paged_kernel`` (decode-first): grid = B * H_kv; one program owns
  the ``G = H // H_kv`` query heads of one KV head.  The cube ``tl.dot``
  needs at least 16 score rows, so the program loads a 16-row affine window
  of query heads starting at ``min(hkv * G, H - 16)`` and stores only the
  G rows it owns.
* ``_gqa_paged_qtile_kernel`` (prefill/ragged): grid = B * H; one program
  owns one query head and loops query blocks of ``BQ`` tokens, so K/V pages
  are read once per (head, 16 tokens) instead of once per token.
  ``_qtile`` is selected when ``T_q > B`` (the decode cases have T_q == B).

Page sizes that are not a power of two (48) are padded to the next power of
two (64) by a small pre-pass; positions/masks use the real page size.
FP8 pools are converted by a flat streaming kernel (or the pad kernel when
combined with PS=48).

OpenTileAS 3.6.0 behaviors that shaped the code (see README):

* a non-affine per-row Q address feeding the dot is miscompiled (AICORE
  0x7bc87, or silently only the first half of D); the affine Q window above
  avoids it;
* a kernel-internal reduce result used as a page-table index aborts AICORE;
  the grid is per request instead;
* 1-D reduce results / 2-D fp32 values stored directly hit a codegen error.
"""

import os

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
def _dequant_2d_kernel(src_ptr, dst_ptr, n_rows,
                       BM: tl.constexpr, BN: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    dt = dst_ptr.dtype.element_ty
    for rb in tl.range(pid * BM, n_rows, NPROG * BM, num_stages=2):
        rows = rb + r
        offs = rows[:, None] * BN + c[None, :]
        mask = rows[:, None] < n_rows
        u = tl.load(src_ptr + offs, mask=mask, other=0)
        v = _e4m3_to_f32(u)
        tl.store(dst_ptr + offs, v.to(dt), mask=mask)


@triton.jit
def _pad_conv_kernel(src_ptr, dst_ptr, NP,
                     PS_SRC: tl.constexpr, PS_DST: tl.constexpr,
                     HKV: tl.constexpr, D: tl.constexpr, IS_FP8: tl.constexpr):
    page = tl.program_id(0)
    row = tl.program_id(1)
    offs = tl.arange(0, HKV * D)
    dst = page * (PS_DST * HKV * D) + row * (HKV * D) + offs
    if row < PS_SRC:
        s = tl.load(src_ptr + page * (PS_SRC * HKV * D) + row * (HKV * D) + offs)
        if IS_FP8:
            v = _e4m3_to_f32(s)
            tl.store(dst_ptr + dst, v.to(dst_ptr.dtype.element_ty))
        else:
            tl.store(dst_ptr + dst, s)
    else:
        tl.store(dst_ptr + dst, tl.zeros((HKV * D,), dst_ptr.dtype.element_ty))


@triton.jit
def _gqa_paged_kernel(
    q_ptr, k_ptr, v_ptr, bt_ptr, cache_ptr, cu_ptr, sinks_ptr, o_ptr,
    cos_ptr, sin_ptr, qscale_ptr, kscale_ptr, vscale_ptr,
    H: tl.constexpr, H_KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    PS_TILE: tl.constexpr, PS_REAL: tl.constexpr, W: tl.constexpr, BM: tl.constexpr,
    SCALE: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    IS_CAUSAL: tl.constexpr, HAS_SINKS: tl.constexpr, SOFTCAP: tl.constexpr,
    ROPE: tl.constexpr, INTERLEAVED: tl.constexpr, ROT_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr, TAIL: tl.constexpr,
    HAS_QS: tl.constexpr, HAS_KS: tl.constexpr, KS_BATCH: tl.constexpr,
    HAS_VS: tl.constexpr, VS_BATCH: tl.constexpr, PIPE_STAGES: tl.constexpr,
    SINGLE_ONLY: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_KV
    hkv = pid % H_KV

    q_start = tl.load(cu_ptr + b)
    q_end = tl.load(cu_ptr + b + 1)
    kv_len = tl.load(cache_ptr + b)
    q_len = q_end - q_start
    n_pages = (kv_len + PS_REAL - 1) // PS_REAL

    # runtime dequantization scales of this (request, KV head)
    qs = 1.0
    if HAS_QS:
        qs = tl.load(qscale_ptr + b * H_KV + hkv).to(tl.float32)
    ks = 1.0
    if HAS_KS:
        if KS_BATCH:
            ks = tl.load(kscale_ptr + b * H_KV + hkv).to(tl.float32)
        else:
            ks = tl.load(kscale_ptr).to(tl.float32)
    vs = 1.0
    if HAS_VS:
        if VS_BATCH:
            vs = tl.load(vscale_ptr + b * H_KV + hkv).to(tl.float32)
        else:
            vs = tl.load(vscale_ptr).to(tl.float32)
    scale_eff = SCALE * qs * ks

    r = tl.arange(0, BM)
    d = tl.arange(0, D)
    # 16-row affine window of valid query heads; this program owns the
    # G heads hkv*G .. hkv*G+G-1, which are rows row_off .. row_off+G-1.
    base = tl.minimum(hkv * G, H - BM)
    row_off = hkv * G - base
    rows_owned = (r >= row_off) & (r < row_off + G)
    h_owned = tl.minimum(tl.maximum(hkv * G + (r - row_off), 0), H - 1)
    dt = q_ptr.dtype.element_ty
    ot = o_ptr.dtype.element_ty
    if ROPE:
        dh = tl.arange(0, ROT_HALF)
        d_rot = tl.arange(0, ROT_DIM)
        odd = (d_rot % 2) == 1
        signv = tl.where(odd, 1.0, -1.0)
        half_idx = d_rot // 2
        if TAIL > 0:
            dtail = tl.arange(0, TAIL)

    kb = tl.arange(0, PS_TILE)
    if SINGLE_ONLY:
        n_qi = tl.where(q_len == 1, 1, 0)
    else:
        n_qi = q_len
    for qi in tl.range(0, n_qi):
        t = q_start + qi
        q_pos = kv_len - q_len + qi

        # ---- Q (rotated when ROPE) ----
        if ROPE:
            if INTERLEAVED:
                qb = q_ptr + t * (H * D) + (base + r)[:, None] * D
                qf = tl.load(qb + d_rot[None, :]).to(tl.float32)
                qp = tl.load(qb + (d_rot + 1)[None, :],
                             mask=(d_rot < ROT_DIM - 1)[None, :], other=0.0).to(tl.float32)
                qm = tl.load(qb + (d_rot - 1)[None, :],
                             mask=(d_rot > 0)[None, :], other=0.0).to(tl.float32)
                qsw = tl.where(odd[None, :], qm, qp)
                cq = tl.load(cos_ptr + q_pos * ROT_HALF + half_idx).to(tl.float32)
                sq = tl.load(sin_ptr + q_pos * ROT_HALF + half_idx).to(tl.float32)
                qrot = (qf * cq[None, :] + qsw * sq[None, :] * signv[None, :]).to(dt)
            else:
                q1 = tl.load(q_ptr + t * (H * D) + (base + r)[:, None] * D
                             + dh[None, :]).to(tl.float32)
                q2 = tl.load(q_ptr + t * (H * D) + (base + r)[:, None] * D
                             + (ROT_HALF + dh)[None, :]).to(tl.float32)
                cq = tl.load(cos_ptr + q_pos * ROT_HALF + dh).to(tl.float32)
                sq = tl.load(sin_ptr + q_pos * ROT_HALF + dh).to(tl.float32)
                q1r = (q1 * cq[None, :] - q2 * sq[None, :]).to(dt)
                q2r = (q2 * cq[None, :] + q1 * sq[None, :]).to(dt)
            if TAIL > 0:
                qt = tl.load(q_ptr + t * (H * D) + (base + r)[:, None] * D
                             + (ROT_DIM + dtail)[None, :])
        else:
            q = tl.load(q_ptr + t * (H * D) + (base + r)[:, None] * D + d[None, :])

        if HAS_SINKS:
            sink = tl.load(sinks_ptr + h_owned, mask=rows_owned, other=0.0)
            m = sink.to(tl.float32)
            l = tl.full((BM,), 1.0, tl.float32)
        else:
            m = tl.full((BM,), -1.0e30, tl.float32)
            l = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

        # First/last page that can hold a visible key for this query token.
        j_start = 0
        if WINDOW_LEFT >= 0:
            j_start = tl.maximum(0, (q_pos - WINDOW_LEFT) // PS_REAL)
        j_end = n_pages
        if IS_CAUSAL:
            j_end = tl.minimum(j_end, q_pos // PS_REAL + 1)
        if WINDOW_RIGHT >= 0:
            j_end = tl.minimum(j_end, (q_pos + WINDOW_RIGHT) // PS_REAL + 1)

        for j in tl.range(j_start, j_end, num_stages=PIPE_STAGES):
            page = tl.load(bt_ptr + b * W + j)
            base_off = page * (PS_TILE * H_KV * D) + hkv * D
            kpos = j * PS_REAL + kb

            if ROPE:
                kvis = (kb < PS_REAL) & (kpos < kv_len)
                if INTERLEAVED:
                    kbase = k_ptr + base_off + kb[:, None] * (H_KV * D)
                    kf = tl.load(kbase + d_rot[None, :]).to(tl.float32)
                    kp = tl.load(kbase + (d_rot + 1)[None, :],
                                 mask=kvis[:, None] & (d_rot < ROT_DIM - 1)[None, :],
                                 other=0.0).to(tl.float32)
                    km = tl.load(kbase + (d_rot - 1)[None, :],
                                 mask=kvis[:, None] & (d_rot > 0)[None, :],
                                 other=0.0).to(tl.float32)
                    ksw = tl.where(odd[None, :], km, kp)
                    if PS_TILE == PS_REAL:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :]).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :]).to(tl.float32)
                    else:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                    krot = (kf * ck + ksw * sk * signv[None, :]).to(dt)
                    s = tl.dot(qrot, tl.trans(krot))
                else:
                    k1 = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + dh[None, :]).to(tl.float32)
                    k2 = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + (ROT_HALF + dh)[None, :]).to(tl.float32)
                    if PS_TILE == PS_REAL:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + dh[None, :]).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + dh[None, :]).to(tl.float32)
                    else:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + dh[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + dh[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                    k1r = (k1 * ck - k2 * sk).to(dt)
                    k2r = (k2 * ck + k1 * sk).to(dt)
                    s = tl.dot(q1r, tl.trans(k1r))
                    s = tl.dot(q2r, tl.trans(k2r), acc=s)
                if TAIL > 0:
                    kt = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + (ROT_DIM + dtail)[None, :])
                    s = tl.dot(qt, tl.trans(kt), acc=s)
                s = s * scale_eff
            else:
                offs = base_off + kb[:, None] * (H_KV * D) + d[None, :]
                k = tl.load(k_ptr + offs)
                s = tl.dot(q, tl.trans(k)) * scale_eff

            if SOFTCAP > 0.0:
                x = s * (1.0 / SOFTCAP)
                x = tl.minimum(tl.maximum(x, -20.0), 20.0)
                e = tl.exp(2.0 * x)
                s = SOFTCAP * ((e - 1.0) / (e + 1.0))

            if ROPE:
                vis = kvis & (kpos < kv_len)
            else:
                vis = (kb < PS_REAL) & (kpos < kv_len)
            if IS_CAUSAL:
                vis = vis & (kpos <= q_pos)
            if WINDOW_LEFT >= 0:
                vis = vis & (kpos >= q_pos - WINDOW_LEFT)
            if WINDOW_RIGHT >= 0:
                vis = vis & (kpos <= q_pos + WINDOW_RIGHT)
            s = tl.where(vis[None, :], s, -1.0e30)

            m_new = tl.maximum(m, tl.max(s, axis=1))
            denom = tl.where(m_new > -1.0e29, m_new, 0.0)
            alpha = tl.exp(m - denom)
            p = tl.exp(s - denom[:, None])
            l = l * alpha + tl.sum(p, axis=1)

            v = tl.load(v_ptr + base_off + kb[:, None] * (H_KV * D) + d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(dt), v)
            m = m_new

        l_safe = tl.where(l > 0.0, l, 1.0)
        o_val = (acc / l_safe[:, None] * vs).to(ot)
        tl.store(o_ptr + t * (H * D) + (base + r)[:, None] * D + d[None, :], o_val,
                 mask=rows_owned[:, None])


@triton.jit
def _gqa_paged_qtile_kernel(
    q_ptr, k_ptr, v_ptr, bt_ptr, cache_ptr, cu_ptr, sinks_ptr, o_ptr,
    cos_ptr, sin_ptr, qscale_ptr, kscale_ptr, vscale_ptr,
    H: tl.constexpr, H_KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    PS_TILE: tl.constexpr, PS_REAL: tl.constexpr, W: tl.constexpr, BQ: tl.constexpr,
    SCALE: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    IS_CAUSAL: tl.constexpr, HAS_SINKS: tl.constexpr, SOFTCAP: tl.constexpr,
    ROPE: tl.constexpr, INTERLEAVED: tl.constexpr, ROT_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr, TAIL: tl.constexpr,
    HAS_QS: tl.constexpr, HAS_KS: tl.constexpr, KS_BATCH: tl.constexpr,
    HAS_VS: tl.constexpr, VS_BATCH: tl.constexpr, PIPE_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    hkv = h // G

    q_start = tl.load(cu_ptr + b)
    q_end = tl.load(cu_ptr + b + 1)
    kv_len = tl.load(cache_ptr + b)
    q_len = q_end - q_start
    n_pages = (kv_len + PS_REAL - 1) // PS_REAL

    qs = 1.0
    if HAS_QS:
        qs = tl.load(qscale_ptr + b * H_KV + hkv).to(tl.float32)
    ks = 1.0
    if HAS_KS:
        if KS_BATCH:
            ks = tl.load(kscale_ptr + b * H_KV + hkv).to(tl.float32)
        else:
            ks = tl.load(kscale_ptr).to(tl.float32)
    vs = 1.0
    if HAS_VS:
        if VS_BATCH:
            vs = tl.load(vscale_ptr + b * H_KV + hkv).to(tl.float32)
        else:
            vs = tl.load(vscale_ptr).to(tl.float32)
    scale_eff = SCALE * qs * ks

    r = tl.arange(0, BQ)
    d = tl.arange(0, D)
    dt = q_ptr.dtype.element_ty
    ot = o_ptr.dtype.element_ty
    if ROPE:
        dh = tl.arange(0, ROT_HALF)
        d_rot = tl.arange(0, ROT_DIM)
        odd = (d_rot % 2) == 1
        signv = tl.where(odd, 1.0, -1.0)
        half_idx = d_rot // 2
        if TAIL > 0:
            dtail = tl.arange(0, TAIL)
    kb = tl.arange(0, PS_TILE)
    if HAS_SINKS:
        sink = tl.load(sinks_ptr + h).to(tl.float32)

    n_qb = tl.where(q_len > 1, (q_len + BQ - 1) // BQ, 0)
    for qbi in tl.range(0, n_qb):
        tok0 = q_start + qbi * BQ
        tok = tok0 + r
        valid = tok < q_end
        q_pos = kv_len - q_len + qbi * BQ + r

        if ROPE:
            if INTERLEAVED:
                qb = q_ptr + tok[:, None] * (H * D) + h * D
                qf = tl.load(qb + d_rot[None, :], mask=valid[:, None],
                             other=0.0).to(tl.float32)
                qp = tl.load(qb + (d_rot + 1)[None, :],
                             mask=valid[:, None] & (d_rot < ROT_DIM - 1)[None, :],
                             other=0.0).to(tl.float32)
                qm = tl.load(qb + (d_rot - 1)[None, :],
                             mask=valid[:, None] & (d_rot > 0)[None, :],
                             other=0.0).to(tl.float32)
                qsw = tl.where(odd[None, :], qm, qp)
                cq = tl.load(cos_ptr + q_pos[:, None] * ROT_HALF + half_idx[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                sq = tl.load(sin_ptr + q_pos[:, None] * ROT_HALF + half_idx[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                qrot = (qf * cq + qsw * sq * signv[None, :]).to(dt)
            else:
                q1 = tl.load(q_ptr + tok[:, None] * (H * D) + h * D + dh[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + tok[:, None] * (H * D) + h * D
                             + (ROT_HALF + dh)[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                cq = tl.load(cos_ptr + q_pos[:, None] * ROT_HALF + dh[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                sq = tl.load(sin_ptr + q_pos[:, None] * ROT_HALF + dh[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float32)
                q1r = (q1 * cq - q2 * sq).to(dt)
                q2r = (q2 * cq + q1 * sq).to(dt)
            if TAIL > 0:
                qt = tl.load(q_ptr + tok[:, None] * (H * D) + h * D
                             + (ROT_DIM + dtail)[None, :], mask=valid[:, None], other=0.0)
        else:
            q = tl.load(q_ptr + tok[:, None] * (H * D) + h * D + d[None, :],
                        mask=valid[:, None], other=0.0)

        if HAS_SINKS:
            m = tl.full((BQ,), 0.0, tl.float32) + sink
            l = tl.full((BQ,), 1.0, tl.float32)
        else:
            m = tl.full((BQ,), -1.0e30, tl.float32)
            l = tl.zeros((BQ,), tl.float32)
        acc = tl.zeros((BQ, D), tl.float32)

        # Earliest/latest page any row of the block can see.
        j_start = 0
        if WINDOW_LEFT >= 0:
            j_start = tl.maximum(0, (kv_len - q_len + qbi * BQ - WINDOW_LEFT) // PS_REAL)
        j_end = n_pages
        if IS_CAUSAL:
            j_end = tl.minimum(j_end, (kv_len - q_len + qbi * BQ + BQ - 1) // PS_REAL + 1)
        if WINDOW_RIGHT >= 0:
            j_end = tl.minimum(j_end, (kv_len - q_len + qbi * BQ + BQ - 1 + WINDOW_RIGHT)
                               // PS_REAL + 1)

        for j in tl.range(j_start, j_end, num_stages=PIPE_STAGES):
            page = tl.load(bt_ptr + b * W + j)
            base_off = page * (PS_TILE * H_KV * D) + hkv * D
            kpos = j * PS_REAL + kb

            if ROPE:
                kvis = (kb < PS_REAL) & (kpos < kv_len)
                if INTERLEAVED:
                    kbase = k_ptr + base_off + kb[:, None] * (H_KV * D)
                    kf = tl.load(kbase + d_rot[None, :]).to(tl.float32)
                    kp = tl.load(kbase + (d_rot + 1)[None, :],
                                 mask=kvis[:, None] & (d_rot < ROT_DIM - 1)[None, :],
                                 other=0.0).to(tl.float32)
                    km = tl.load(kbase + (d_rot - 1)[None, :],
                                 mask=kvis[:, None] & (d_rot > 0)[None, :],
                                 other=0.0).to(tl.float32)
                    ksw = tl.where(odd[None, :], km, kp)
                    if PS_TILE == PS_REAL:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :]).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :]).to(tl.float32)
                    else:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + half_idx[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                    krot = (kf * ck + ksw * sk * signv[None, :]).to(dt)
                    s = tl.dot(qrot, tl.trans(krot))
                else:
                    k1 = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + dh[None, :]).to(tl.float32)
                    k2 = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + (ROT_HALF + dh)[None, :]).to(tl.float32)
                    if PS_TILE == PS_REAL:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + dh[None, :]).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + dh[None, :]).to(tl.float32)
                    else:
                        ck = tl.load(cos_ptr + kpos[:, None] * ROT_HALF + dh[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                        sk = tl.load(sin_ptr + kpos[:, None] * ROT_HALF + dh[None, :],
                                     mask=kvis[:, None], other=0.0).to(tl.float32)
                    k1r = (k1 * ck - k2 * sk).to(dt)
                    k2r = (k2 * ck + k1 * sk).to(dt)
                    s = tl.dot(q1r, tl.trans(k1r))
                    s = tl.dot(q2r, tl.trans(k2r), acc=s)
                if TAIL > 0:
                    kt = tl.load(k_ptr + base_off + kb[:, None] * (H_KV * D)
                                 + (ROT_DIM + dtail)[None, :])
                    s = tl.dot(qt, tl.trans(kt), acc=s)
                s = s * scale_eff
            else:
                offs = base_off + kb[:, None] * (H_KV * D) + d[None, :]
                k = tl.load(k_ptr + offs)
                s = tl.dot(q, tl.trans(k)) * scale_eff

            if SOFTCAP > 0.0:
                x = s * (1.0 / SOFTCAP)
                x = tl.minimum(tl.maximum(x, -20.0), 20.0)
                e = tl.exp(2.0 * x)
                s = SOFTCAP * ((e - 1.0) / (e + 1.0))

            vis = (kb[None, :] < PS_REAL) & (kpos[None, :] < kv_len)
            if IS_CAUSAL:
                vis = vis & (kpos[None, :] <= q_pos[:, None])
            if WINDOW_LEFT >= 0:
                vis = vis & (kpos[None, :] >= (q_pos[:, None] - WINDOW_LEFT))
            if WINDOW_RIGHT >= 0:
                vis = vis & (kpos[None, :] <= (q_pos[:, None] + WINDOW_RIGHT))
            s = tl.where(vis, s, -1.0e30)

            m_new = tl.maximum(m, tl.max(s, axis=1))
            denom = tl.where(m_new > -1.0e29, m_new, 0.0)
            alpha = tl.exp(m - denom)
            p = tl.exp(s - denom[:, None])
            l = l * alpha + tl.sum(p, axis=1)

            v = tl.load(v_ptr + base_off + kb[:, None] * (H_KV * D) + d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(dt), v)
            m = m_new

        l_safe = tl.where(l > 0.0, l, 1.0)
        o_val = (acc / l_safe[:, None] * vs).to(ot)
        tl.store(o_ptr + tok[:, None] * (H * D) + h * D + d[None, :], o_val,
                 mask=valid[:, None])


def _is_fp8(t):
    return t is not None and t.dtype == torch.float8_e4m3fn


def _flat_dequant(src, dst):
    n = src.numel()
    assert n % 256 == 0, "flat dequant expects a multiple of 256 elements"
    src_u8 = src.view(torch.uint8).contiguous()
    _dequant_2d_kernel[(224,)](src_u8, dst, n // 256, 16, 256, 224, num_warps=4)


def _pad_convert(src, dst, src_ps, dst_ps, hkv, d):
    npages = src.shape[0]
    is_fp8 = _is_fp8(src)
    src_arg = src.view(torch.uint8).contiguous() if is_fp8 else src
    grid = (npages, dst_ps)
    _pad_conv_kernel[grid](src_arg, dst, npages, src_ps, dst_ps, hkv, d, is_fp8,
                           num_warps=4)


def gqa_paged(
    q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
    q_scale=None, k_scale=None, v_scale=None,
    rope_cos=None, rope_sin=None, sinks=None,
    *, is_causal=True, window_size_left=-1, window_size_right=-1,
    sm_scale=None, softcap=None, out_dtype=None,
    pos_encoding_mode="none", rotary_dim=None, rope_layout="neox",
    num_warps=4, pipe_stages=2, q_block=None, use_qtile=None,
):
    """Paged GQA forward (16-bit and FP8 Q/KV; see module docstring)."""
    if q.ndim != 3 or k_pages.ndim != 4 or page_table.ndim != 2:
        raise ValueError("GQAPaged: bad input ranks")
    q_fp8 = _is_fp8(q)
    kv_fp8 = _is_fp8(k_pages)
    if q_fp8:
        compute = torch.float16
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError(f"GQAPaged: unsupported q dtype {q.dtype}")
        compute = q.dtype
        if out_dtype is None:
            out_dtype = q.dtype
        if out_dtype != q.dtype:
            raise NotImplementedError("GQAPaged: out_dtype must equal q dtype for 16-bit Q")
    if v_pages.dtype != k_pages.dtype:
        raise ValueError("GQAPaged: k_pages/v_pages dtypes differ")
    if not q_fp8 and not kv_fp8 and k_pages.dtype != compute:
        raise ValueError("GQAPaged: 16-bit q/k_pages dtype mismatch")

    T_q, H, D = q.shape
    NP, PS_REAL, H_KV, D_kv = k_pages.shape
    B, W = page_table.shape
    assert D_kv == D
    assert H % H_KV == 0
    assert (D & (D - 1)) == 0, "head dim must be a power of two"
    assert page_table.shape[0] == cache_seqlens.shape[0] == cu_seqlens_q.shape[0] - 1
    G = H // H_KV

    # ---- page-size padding (PS=48 -> 64) ----
    if PS_REAL >= 16 and (PS_REAL & (PS_REAL - 1)) == 0:
        PS_TILE = PS_REAL
    else:
        PS_TILE = max(16, triton.next_power_of_2(PS_REAL))

    # ---- FP8 / padding pre-pass ----
    if q_fp8:
        q_run = torch.empty((T_q, H, D), dtype=compute, device=q.device)
        _flat_dequant(q, q_run)
    else:
        q_run = q
    if PS_TILE == PS_REAL and not kv_fp8:
        k_run, v_run = k_pages, v_pages
    else:
        k_run = torch.empty((NP, PS_TILE, H_KV, D), dtype=compute, device=k_pages.device)
        v_run = torch.empty_like(k_run)
        if PS_TILE == PS_REAL:
            _flat_dequant(k_pages, k_run)
            _flat_dequant(v_pages, v_run)
        else:
            _pad_convert(k_pages, k_run, PS_REAL, PS_TILE, H_KV, D)
            _pad_convert(v_pages, v_run, PS_REAL, PS_TILE, H_KV, D)

    # ---- scales ----
    has_qs = q_scale is not None
    has_ks = k_scale is not None
    has_vs = v_scale is not None
    if has_qs:
        assert q_scale.numel() == B * H_KV, "q_scale must be [B, H_kv]"
    if has_ks:
        assert k_scale.numel() in (1, B * H_KV), "k_scale must be [1] or [B, H_kv]"
    if has_vs:
        assert v_scale.numel() in (1, B * H_KV), "v_scale must be [1] or [B, H_kv]"
    ks_batch = has_ks and k_scale.numel() > 1
    vs_batch = has_vs and v_scale.numel() > 1

    # ---- rope ----
    rope = pos_encoding_mode == "rope"
    interleaved = False
    rot_dim = 0
    rot_half = 0
    tail = 0
    if rope:
        if rope_layout not in ("neox", "interleaved"):
            raise NotImplementedError(f"GQAPaged: unsupported rope_layout {rope_layout}")
        if rope_cos is None or rope_sin is None:
            raise ValueError("GQAPaged: pos_encoding_mode='rope' needs rope_cos/rope_sin")
        rot_dim = D if rotary_dim is None else int(rotary_dim)
        if rot_dim <= 0 or rot_dim % 2 or rot_dim > D:
            raise ValueError(f"GQAPaged: bad rotary_dim {rot_dim}")
        rot_half = rot_dim // 2
        tail = D - rot_dim
        if rot_half & (rot_half - 1):
            raise NotImplementedError("GQAPaged: rotary_dim/2 must be a power of two")
        if tail and (tail & (tail - 1)):
            raise NotImplementedError("GQAPaged: D-rotary_dim must be a power of two")
        if rope_cos.shape[1] != rot_half:
            raise ValueError("GQAPaged: rope table width != rotary_dim/2")
        interleaved = rope_layout == "interleaved"
    elif rope_cos is not None or rope_sin is not None:
        raise ValueError("GQAPaged: rope tables given without rope mode")

    if sm_scale is None:
        sm_scale = D ** -0.5
    softcap = 0.0 if softcap is None or softcap <= 0 else float(softcap)
    has_sinks = sinks is not None

    # ---- kernel selection ----
    if use_qtile is None:
        use_qtile = T_q > B
    if q_block is None:
        q_block = int(os.environ.get("GQA_QTILE_BQ", "128"))
    qtile = bool(use_qtile)
    BM = max(16, triton.next_power_of_2(G))
    if not qtile:
        assert H >= BM, "H must be at least the 16-row dot minimum"

    out = torch.empty((T_q, H, D), dtype=out_dtype, device=q.device)
    scales = (
        q_scale if has_qs else q_run,
        k_scale if has_ks else q_run,
        v_scale if has_vs else q_run,
    )
    common = (
        q_run, k_run, v_run, page_table, cache_seqlens, cu_seqlens_q,
        sinks if has_sinks else q_run, out,
        rope_cos if rope else q_run, rope_sin if rope else q_run,
        *scales,
    )
    flags = (
        H, H_KV, G, D, PS_TILE, PS_REAL, W,
    )
    if qtile:
        BQ = int(q_block)
        if PS_TILE != PS_REAL and BQ > 64:
            # OpenTileAS 3.6.0 miscompiles the qtile kernel (dominance error on the
            # page-row iota) when BQ=128 is combined with a padded page tile (PS=48);
            # PS=48 cases keep BQ=64.
            BQ = 64
        # single-token requests (q_len == 1) go to the GQA-grouped decode kernel;
        # the qtile kernel handles q_len > 1 (and q_len == 0 is skipped by both).
        _gqa_paged_kernel[(B * H_KV,)](
            *common, *flags, BM,
            float(sm_scale), int(window_size_left), int(window_size_right),
            bool(is_causal), has_sinks, softcap,
            rope, interleaved, rot_dim, rot_half, tail,
            has_qs, has_ks, ks_batch, has_vs, vs_batch, int(pipe_stages), True,
            num_warps=num_warps, multibuffer=False,
        )
        _gqa_paged_qtile_kernel[(B * H,)](
            *common, *flags, BQ,
            float(sm_scale), int(window_size_left), int(window_size_right),
            bool(is_causal), has_sinks, softcap,
            rope, interleaved, rot_dim, rot_half, tail,
            has_qs, has_ks, ks_batch, has_vs, vs_batch, int(pipe_stages),
            num_warps=num_warps, multibuffer=False,
        )
    else:
        _gqa_paged_kernel[(B * H_KV,)](
            *common, *flags, BM,
            float(sm_scale), int(window_size_left), int(window_size_right),
            bool(is_causal), has_sinks, softcap,
            rope, interleaved, rot_dim, rot_half, tail,
            has_qs, has_ks, ks_batch, has_vs, vs_batch, int(pipe_stages), False,
            num_warps=num_warps, multibuffer=False,
        )
    return out

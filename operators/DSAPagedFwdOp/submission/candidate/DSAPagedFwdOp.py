"""OpenTileIR/Triton DSAPagedFwdOp sparse attention over paged FP8 latent cache."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu

_FP8_LUT = {}


def _get_fp8_lut(device):
    key = str(device)
    lut = _FP8_LUT.get(key)
    if lut is None:
        codes = torch.arange(256, dtype=torch.uint8)
        vals = codes.view(torch.float8_e4m3fn).to(torch.float32)
        vals = torch.nan_to_num(vals, nan=0.0, posinf=448.0, neginf=-448.0)
        lut = vals.to(device)
        _FP8_LUT[key] = lut
    return lut


@triton.jit
def _dsa_paged_kernel(
    q_ptr,
    kv_u8_ptr,
    kv_f32_ptr,
    kv_bf16_ptr,
    lut_ptr,
    bt_ptr,
    seq_ptr,
    idx_ptr,
    o_ptr,
    lse_ptr,
    H,
    Sq,
    W,
    K,
    PS,
    scale,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    b = pid // Sq
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)
    pid64 = pid.to(tl.int64)
    q_base = (pid64 * H + h64) * 576
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    q_lat = tl.load(q_ptr + q_base + d512).to(tl.float32)
    q_rope = tl.load(q_ptr + q_base + 512 + d64).to(tl.float32)
    cache_len = tl.load(seq_ptr + b)
    idx_base = pid64 * K

    m_i = -1.0e38
    l_i = 0.0
    acc = tl.zeros([512], dtype=tl.float32)
    num_tiles = (K + BLOCK_K - 1) // BLOCK_K
    for t in tl.range(0, num_tiles):
        slot = t * BLOCK_K + tl.arange(0, BLOCK_K)
        slot_valid = slot < K
        pos = tl.load(idx_ptr + idx_base + slot, mask=slot_valid, other=-1)
        valid = slot_valid & (pos >= 0) & (pos < cache_len)
        pos_safe = tl.where(valid, pos, 0)
        page = pos_safe // PS
        off = pos_safe - page * PS
        page_id = tl.load(bt_ptr + b64 * W + page, mask=valid, other=0)
        row = page_id.to(tl.int64) * PS + off.to(tl.int64)

        u = tl.load(
            kv_u8_ptr + row[:, None] * 656 + d512[None, :],
            mask=valid[:, None],
            other=0,
        )
        fp8 = tl.load(lut_ptr + u.to(tl.int64))
        row_f = row * 164
        s0 = tl.load(kv_f32_ptr + row_f + 128, mask=valid, other=0.0)
        s1 = tl.load(kv_f32_ptr + row_f + 129, mask=valid, other=0.0)
        s2 = tl.load(kv_f32_ptr + row_f + 130, mask=valid, other=0.0)
        s3 = tl.load(kv_f32_ptr + row_f + 131, mask=valid, other=0.0)
        g = d512 // 128
        scale_full = tl.where(
            g[None, :] == 0,
            s0[:, None],
            tl.where(
                g[None, :] == 1,
                s1[:, None],
                tl.where(g[None, :] == 2, s2[:, None], s3[:, None]),
            ),
        )
        v_tile = fp8 * scale_full

        row_b = row * 328
        rope = tl.load(
            kv_bf16_ptr + row_b[:, None] + 264 + d64[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        dot_lat = tl.sum(v_tile * q_lat[None, :], axis=1)
        dot_rope = tl.sum(rope * q_rope[None, :], axis=1)
        scores = scale * (dot_lat + dot_rope)
        scores = tl.where(valid, scores, -1.0e38)
        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = alpha * l_i + tl.sum(probs, axis=0)
        acc = alpha * acc + tl.sum(probs[:, None] * v_tile, axis=0)
        m_i = m_new

    out = tl.where(l_i > 0.0, acc / l_i, 0.0)
    tl.store(
        o_ptr + (pid64 * H + h64) * 512 + d512,
        out.to(o_ptr.dtype.element_ty),
    )
    lse_val = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h64, lse_val)


@triton.jit
def _dsa_paged_kernel_hb(
    q_ptr, kv_u8_ptr, kv_f32_ptr, kv_bf16_ptr,
    bt_ptr, seq_ptr, idx_ptr, o_ptr, lse_ptr,
    H, Sq, W, K, PS, scale, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    hb = tl.program_id(1)
    b = pid // Sq
    b64 = b.to(tl.int64)
    pid64 = pid.to(tl.int64)
    h_base = hb * 16
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    m0 = -1.0e38
    l0 = 0.0
    acc0 = tl.zeros([512], dtype=tl.float32)
    m1 = -1.0e38
    l1 = 0.0
    acc1 = tl.zeros([512], dtype=tl.float32)
    m2 = -1.0e38
    l2 = 0.0
    acc2 = tl.zeros([512], dtype=tl.float32)
    m3 = -1.0e38
    l3 = 0.0
    acc3 = tl.zeros([512], dtype=tl.float32)
    m4 = -1.0e38
    l4 = 0.0
    acc4 = tl.zeros([512], dtype=tl.float32)
    m5 = -1.0e38
    l5 = 0.0
    acc5 = tl.zeros([512], dtype=tl.float32)
    m6 = -1.0e38
    l6 = 0.0
    acc6 = tl.zeros([512], dtype=tl.float32)
    m7 = -1.0e38
    l7 = 0.0
    acc7 = tl.zeros([512], dtype=tl.float32)
    m8 = -1.0e38
    l8 = 0.0
    acc8 = tl.zeros([512], dtype=tl.float32)
    m9 = -1.0e38
    l9 = 0.0
    acc9 = tl.zeros([512], dtype=tl.float32)
    m10 = -1.0e38
    l10 = 0.0
    acc10 = tl.zeros([512], dtype=tl.float32)
    m11 = -1.0e38
    l11 = 0.0
    acc11 = tl.zeros([512], dtype=tl.float32)
    m12 = -1.0e38
    l12 = 0.0
    acc12 = tl.zeros([512], dtype=tl.float32)
    m13 = -1.0e38
    l13 = 0.0
    acc13 = tl.zeros([512], dtype=tl.float32)
    m14 = -1.0e38
    l14 = 0.0
    acc14 = tl.zeros([512], dtype=tl.float32)
    m15 = -1.0e38
    l15 = 0.0
    acc15 = tl.zeros([512], dtype=tl.float32)
    cache_len = tl.load(seq_ptr + b)
    idx_base = pid64 * K
    num_tiles = (K + BLOCK_K - 1) // BLOCK_K
    for t in tl.range(0, num_tiles):
        slot = t * BLOCK_K + tl.arange(0, BLOCK_K)
        slot_valid = slot < K
        pos = tl.load(idx_ptr + idx_base + slot, mask=slot_valid, other=-1)
        valid = slot_valid & (pos >= 0) & (pos < cache_len)
        pos_safe = tl.where(valid, pos, 0)
        page = pos_safe // PS
        off = pos_safe - page * PS
        page_id = tl.load(bt_ptr + b64 * W + page, mask=valid, other=0)
        row = page_id.to(tl.int64) * PS + off.to(tl.int64)
        u = tl.load(kv_u8_ptr + row[:, None] * 656 + d512[None, :], mask=valid[:, None], other=0)
        ui = u.to(tl.int32)
        sign = (ui >> 7) & 1
        ex = (ui >> 3) & 15
        mant = ui & 7
        mf = mant.to(tl.float32)
        mag = tl.where(ex == 0, mf * 0.001953125,
                       (1.0 + mf * 0.125) * tl.exp2((ex - 7).to(tl.float32)))
        fp8 = tl.where(sign != 0, -mag, mag)
        row_f = row * 164
        s0 = tl.load(kv_f32_ptr + row_f + 128, mask=valid, other=0.0)
        s1 = tl.load(kv_f32_ptr + row_f + 129, mask=valid, other=0.0)
        s2 = tl.load(kv_f32_ptr + row_f + 130, mask=valid, other=0.0)
        s3 = tl.load(kv_f32_ptr + row_f + 131, mask=valid, other=0.0)
        g = d512 // 128
        scale_full = tl.where(g[None, :] == 0, s0[:, None],
                              tl.where(g[None, :] == 1, s1[:, None],
                                       tl.where(g[None, :] == 2, s2[:, None], s3[:, None])))
        v_tile = fp8 * scale_full
        rope = tl.load(kv_bf16_ptr + row[:, None] * 328 + 264 + d64[None, :],
                       mask=valid[:, None], other=0.0).to(tl.float32)
        ql0 = tl.load(q_ptr + (pid64 * H + h_base + 0) * 576 + d512).to(tl.float32)
        qr0 = tl.load(q_ptr + (pid64 * H + h_base + 0) * 576 + 512 + d64).to(tl.float32)
        sc0 = scale * (tl.sum(v_tile * ql0[None, :], axis=1) + tl.sum(rope * qr0[None, :], axis=1))
        sc0 = tl.where(valid, sc0, -1.0e38)
        mn0 = tl.maximum(m0, tl.max(sc0, axis=0))
        al0 = tl.exp(m0 - mn0)
        pr0 = tl.where(valid, tl.exp(sc0 - mn0), 0.0)
        l0 = al0 * l0 + tl.sum(pr0, axis=0)
        acc0 = al0 * acc0 + tl.sum(pr0[:, None] * v_tile, axis=0)
        m0 = mn0
        ql1 = tl.load(q_ptr + (pid64 * H + h_base + 1) * 576 + d512).to(tl.float32)
        qr1 = tl.load(q_ptr + (pid64 * H + h_base + 1) * 576 + 512 + d64).to(tl.float32)
        sc1 = scale * (tl.sum(v_tile * ql1[None, :], axis=1) + tl.sum(rope * qr1[None, :], axis=1))
        sc1 = tl.where(valid, sc1, -1.0e38)
        mn1 = tl.maximum(m1, tl.max(sc1, axis=0))
        al1 = tl.exp(m1 - mn1)
        pr1 = tl.where(valid, tl.exp(sc1 - mn1), 0.0)
        l1 = al1 * l1 + tl.sum(pr1, axis=0)
        acc1 = al1 * acc1 + tl.sum(pr1[:, None] * v_tile, axis=0)
        m1 = mn1
        ql2 = tl.load(q_ptr + (pid64 * H + h_base + 2) * 576 + d512).to(tl.float32)
        qr2 = tl.load(q_ptr + (pid64 * H + h_base + 2) * 576 + 512 + d64).to(tl.float32)
        sc2 = scale * (tl.sum(v_tile * ql2[None, :], axis=1) + tl.sum(rope * qr2[None, :], axis=1))
        sc2 = tl.where(valid, sc2, -1.0e38)
        mn2 = tl.maximum(m2, tl.max(sc2, axis=0))
        al2 = tl.exp(m2 - mn2)
        pr2 = tl.where(valid, tl.exp(sc2 - mn2), 0.0)
        l2 = al2 * l2 + tl.sum(pr2, axis=0)
        acc2 = al2 * acc2 + tl.sum(pr2[:, None] * v_tile, axis=0)
        m2 = mn2
        ql3 = tl.load(q_ptr + (pid64 * H + h_base + 3) * 576 + d512).to(tl.float32)
        qr3 = tl.load(q_ptr + (pid64 * H + h_base + 3) * 576 + 512 + d64).to(tl.float32)
        sc3 = scale * (tl.sum(v_tile * ql3[None, :], axis=1) + tl.sum(rope * qr3[None, :], axis=1))
        sc3 = tl.where(valid, sc3, -1.0e38)
        mn3 = tl.maximum(m3, tl.max(sc3, axis=0))
        al3 = tl.exp(m3 - mn3)
        pr3 = tl.where(valid, tl.exp(sc3 - mn3), 0.0)
        l3 = al3 * l3 + tl.sum(pr3, axis=0)
        acc3 = al3 * acc3 + tl.sum(pr3[:, None] * v_tile, axis=0)
        m3 = mn3
        ql4 = tl.load(q_ptr + (pid64 * H + h_base + 4) * 576 + d512).to(tl.float32)
        qr4 = tl.load(q_ptr + (pid64 * H + h_base + 4) * 576 + 512 + d64).to(tl.float32)
        sc4 = scale * (tl.sum(v_tile * ql4[None, :], axis=1) + tl.sum(rope * qr4[None, :], axis=1))
        sc4 = tl.where(valid, sc4, -1.0e38)
        mn4 = tl.maximum(m4, tl.max(sc4, axis=0))
        al4 = tl.exp(m4 - mn4)
        pr4 = tl.where(valid, tl.exp(sc4 - mn4), 0.0)
        l4 = al4 * l4 + tl.sum(pr4, axis=0)
        acc4 = al4 * acc4 + tl.sum(pr4[:, None] * v_tile, axis=0)
        m4 = mn4
        ql5 = tl.load(q_ptr + (pid64 * H + h_base + 5) * 576 + d512).to(tl.float32)
        qr5 = tl.load(q_ptr + (pid64 * H + h_base + 5) * 576 + 512 + d64).to(tl.float32)
        sc5 = scale * (tl.sum(v_tile * ql5[None, :], axis=1) + tl.sum(rope * qr5[None, :], axis=1))
        sc5 = tl.where(valid, sc5, -1.0e38)
        mn5 = tl.maximum(m5, tl.max(sc5, axis=0))
        al5 = tl.exp(m5 - mn5)
        pr5 = tl.where(valid, tl.exp(sc5 - mn5), 0.0)
        l5 = al5 * l5 + tl.sum(pr5, axis=0)
        acc5 = al5 * acc5 + tl.sum(pr5[:, None] * v_tile, axis=0)
        m5 = mn5
        ql6 = tl.load(q_ptr + (pid64 * H + h_base + 6) * 576 + d512).to(tl.float32)
        qr6 = tl.load(q_ptr + (pid64 * H + h_base + 6) * 576 + 512 + d64).to(tl.float32)
        sc6 = scale * (tl.sum(v_tile * ql6[None, :], axis=1) + tl.sum(rope * qr6[None, :], axis=1))
        sc6 = tl.where(valid, sc6, -1.0e38)
        mn6 = tl.maximum(m6, tl.max(sc6, axis=0))
        al6 = tl.exp(m6 - mn6)
        pr6 = tl.where(valid, tl.exp(sc6 - mn6), 0.0)
        l6 = al6 * l6 + tl.sum(pr6, axis=0)
        acc6 = al6 * acc6 + tl.sum(pr6[:, None] * v_tile, axis=0)
        m6 = mn6
        ql7 = tl.load(q_ptr + (pid64 * H + h_base + 7) * 576 + d512).to(tl.float32)
        qr7 = tl.load(q_ptr + (pid64 * H + h_base + 7) * 576 + 512 + d64).to(tl.float32)
        sc7 = scale * (tl.sum(v_tile * ql7[None, :], axis=1) + tl.sum(rope * qr7[None, :], axis=1))
        sc7 = tl.where(valid, sc7, -1.0e38)
        mn7 = tl.maximum(m7, tl.max(sc7, axis=0))
        al7 = tl.exp(m7 - mn7)
        pr7 = tl.where(valid, tl.exp(sc7 - mn7), 0.0)
        l7 = al7 * l7 + tl.sum(pr7, axis=0)
        acc7 = al7 * acc7 + tl.sum(pr7[:, None] * v_tile, axis=0)
        m7 = mn7
        ql8 = tl.load(q_ptr + (pid64 * H + h_base + 8) * 576 + d512).to(tl.float32)
        qr8 = tl.load(q_ptr + (pid64 * H + h_base + 8) * 576 + 512 + d64).to(tl.float32)
        sc8 = scale * (tl.sum(v_tile * ql8[None, :], axis=1) + tl.sum(rope * qr8[None, :], axis=1))
        sc8 = tl.where(valid, sc8, -1.0e38)
        mn8 = tl.maximum(m8, tl.max(sc8, axis=0))
        al8 = tl.exp(m8 - mn8)
        pr8 = tl.where(valid, tl.exp(sc8 - mn8), 0.0)
        l8 = al8 * l8 + tl.sum(pr8, axis=0)
        acc8 = al8 * acc8 + tl.sum(pr8[:, None] * v_tile, axis=0)
        m8 = mn8
        ql9 = tl.load(q_ptr + (pid64 * H + h_base + 9) * 576 + d512).to(tl.float32)
        qr9 = tl.load(q_ptr + (pid64 * H + h_base + 9) * 576 + 512 + d64).to(tl.float32)
        sc9 = scale * (tl.sum(v_tile * ql9[None, :], axis=1) + tl.sum(rope * qr9[None, :], axis=1))
        sc9 = tl.where(valid, sc9, -1.0e38)
        mn9 = tl.maximum(m9, tl.max(sc9, axis=0))
        al9 = tl.exp(m9 - mn9)
        pr9 = tl.where(valid, tl.exp(sc9 - mn9), 0.0)
        l9 = al9 * l9 + tl.sum(pr9, axis=0)
        acc9 = al9 * acc9 + tl.sum(pr9[:, None] * v_tile, axis=0)
        m9 = mn9
        ql10 = tl.load(q_ptr + (pid64 * H + h_base + 10) * 576 + d512).to(tl.float32)
        qr10 = tl.load(q_ptr + (pid64 * H + h_base + 10) * 576 + 512 + d64).to(tl.float32)
        sc10 = scale * (tl.sum(v_tile * ql10[None, :], axis=1) + tl.sum(rope * qr10[None, :], axis=1))
        sc10 = tl.where(valid, sc10, -1.0e38)
        mn10 = tl.maximum(m10, tl.max(sc10, axis=0))
        al10 = tl.exp(m10 - mn10)
        pr10 = tl.where(valid, tl.exp(sc10 - mn10), 0.0)
        l10 = al10 * l10 + tl.sum(pr10, axis=0)
        acc10 = al10 * acc10 + tl.sum(pr10[:, None] * v_tile, axis=0)
        m10 = mn10
        ql11 = tl.load(q_ptr + (pid64 * H + h_base + 11) * 576 + d512).to(tl.float32)
        qr11 = tl.load(q_ptr + (pid64 * H + h_base + 11) * 576 + 512 + d64).to(tl.float32)
        sc11 = scale * (tl.sum(v_tile * ql11[None, :], axis=1) + tl.sum(rope * qr11[None, :], axis=1))
        sc11 = tl.where(valid, sc11, -1.0e38)
        mn11 = tl.maximum(m11, tl.max(sc11, axis=0))
        al11 = tl.exp(m11 - mn11)
        pr11 = tl.where(valid, tl.exp(sc11 - mn11), 0.0)
        l11 = al11 * l11 + tl.sum(pr11, axis=0)
        acc11 = al11 * acc11 + tl.sum(pr11[:, None] * v_tile, axis=0)
        m11 = mn11
        ql12 = tl.load(q_ptr + (pid64 * H + h_base + 12) * 576 + d512).to(tl.float32)
        qr12 = tl.load(q_ptr + (pid64 * H + h_base + 12) * 576 + 512 + d64).to(tl.float32)
        sc12 = scale * (tl.sum(v_tile * ql12[None, :], axis=1) + tl.sum(rope * qr12[None, :], axis=1))
        sc12 = tl.where(valid, sc12, -1.0e38)
        mn12 = tl.maximum(m12, tl.max(sc12, axis=0))
        al12 = tl.exp(m12 - mn12)
        pr12 = tl.where(valid, tl.exp(sc12 - mn12), 0.0)
        l12 = al12 * l12 + tl.sum(pr12, axis=0)
        acc12 = al12 * acc12 + tl.sum(pr12[:, None] * v_tile, axis=0)
        m12 = mn12
        ql13 = tl.load(q_ptr + (pid64 * H + h_base + 13) * 576 + d512).to(tl.float32)
        qr13 = tl.load(q_ptr + (pid64 * H + h_base + 13) * 576 + 512 + d64).to(tl.float32)
        sc13 = scale * (tl.sum(v_tile * ql13[None, :], axis=1) + tl.sum(rope * qr13[None, :], axis=1))
        sc13 = tl.where(valid, sc13, -1.0e38)
        mn13 = tl.maximum(m13, tl.max(sc13, axis=0))
        al13 = tl.exp(m13 - mn13)
        pr13 = tl.where(valid, tl.exp(sc13 - mn13), 0.0)
        l13 = al13 * l13 + tl.sum(pr13, axis=0)
        acc13 = al13 * acc13 + tl.sum(pr13[:, None] * v_tile, axis=0)
        m13 = mn13
        ql14 = tl.load(q_ptr + (pid64 * H + h_base + 14) * 576 + d512).to(tl.float32)
        qr14 = tl.load(q_ptr + (pid64 * H + h_base + 14) * 576 + 512 + d64).to(tl.float32)
        sc14 = scale * (tl.sum(v_tile * ql14[None, :], axis=1) + tl.sum(rope * qr14[None, :], axis=1))
        sc14 = tl.where(valid, sc14, -1.0e38)
        mn14 = tl.maximum(m14, tl.max(sc14, axis=0))
        al14 = tl.exp(m14 - mn14)
        pr14 = tl.where(valid, tl.exp(sc14 - mn14), 0.0)
        l14 = al14 * l14 + tl.sum(pr14, axis=0)
        acc14 = al14 * acc14 + tl.sum(pr14[:, None] * v_tile, axis=0)
        m14 = mn14
        ql15 = tl.load(q_ptr + (pid64 * H + h_base + 15) * 576 + d512).to(tl.float32)
        qr15 = tl.load(q_ptr + (pid64 * H + h_base + 15) * 576 + 512 + d64).to(tl.float32)
        sc15 = scale * (tl.sum(v_tile * ql15[None, :], axis=1) + tl.sum(rope * qr15[None, :], axis=1))
        sc15 = tl.where(valid, sc15, -1.0e38)
        mn15 = tl.maximum(m15, tl.max(sc15, axis=0))
        al15 = tl.exp(m15 - mn15)
        pr15 = tl.where(valid, tl.exp(sc15 - mn15), 0.0)
        l15 = al15 * l15 + tl.sum(pr15, axis=0)
        acc15 = al15 * acc15 + tl.sum(pr15[:, None] * v_tile, axis=0)
        m15 = mn15
    inv0 = tl.where(l0 > 0.0, 1.0 / l0, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 0) * 512 + d512, (acc0 * inv0).to(o_ptr.dtype.element_ty))
    lse0 = tl.where(l0 > 0.0, m0 + tl.log(l0), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 0, lse0)
    inv1 = tl.where(l1 > 0.0, 1.0 / l1, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 1) * 512 + d512, (acc1 * inv1).to(o_ptr.dtype.element_ty))
    lse1 = tl.where(l1 > 0.0, m1 + tl.log(l1), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 1, lse1)
    inv2 = tl.where(l2 > 0.0, 1.0 / l2, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 2) * 512 + d512, (acc2 * inv2).to(o_ptr.dtype.element_ty))
    lse2 = tl.where(l2 > 0.0, m2 + tl.log(l2), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 2, lse2)
    inv3 = tl.where(l3 > 0.0, 1.0 / l3, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 3) * 512 + d512, (acc3 * inv3).to(o_ptr.dtype.element_ty))
    lse3 = tl.where(l3 > 0.0, m3 + tl.log(l3), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 3, lse3)
    inv4 = tl.where(l4 > 0.0, 1.0 / l4, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 4) * 512 + d512, (acc4 * inv4).to(o_ptr.dtype.element_ty))
    lse4 = tl.where(l4 > 0.0, m4 + tl.log(l4), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 4, lse4)
    inv5 = tl.where(l5 > 0.0, 1.0 / l5, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 5) * 512 + d512, (acc5 * inv5).to(o_ptr.dtype.element_ty))
    lse5 = tl.where(l5 > 0.0, m5 + tl.log(l5), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 5, lse5)
    inv6 = tl.where(l6 > 0.0, 1.0 / l6, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 6) * 512 + d512, (acc6 * inv6).to(o_ptr.dtype.element_ty))
    lse6 = tl.where(l6 > 0.0, m6 + tl.log(l6), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 6, lse6)
    inv7 = tl.where(l7 > 0.0, 1.0 / l7, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 7) * 512 + d512, (acc7 * inv7).to(o_ptr.dtype.element_ty))
    lse7 = tl.where(l7 > 0.0, m7 + tl.log(l7), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 7, lse7)
    inv8 = tl.where(l8 > 0.0, 1.0 / l8, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 8) * 512 + d512, (acc8 * inv8).to(o_ptr.dtype.element_ty))
    lse8 = tl.where(l8 > 0.0, m8 + tl.log(l8), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 8, lse8)
    inv9 = tl.where(l9 > 0.0, 1.0 / l9, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 9) * 512 + d512, (acc9 * inv9).to(o_ptr.dtype.element_ty))
    lse9 = tl.where(l9 > 0.0, m9 + tl.log(l9), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 9, lse9)
    inv10 = tl.where(l10 > 0.0, 1.0 / l10, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 10) * 512 + d512, (acc10 * inv10).to(o_ptr.dtype.element_ty))
    lse10 = tl.where(l10 > 0.0, m10 + tl.log(l10), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 10, lse10)
    inv11 = tl.where(l11 > 0.0, 1.0 / l11, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 11) * 512 + d512, (acc11 * inv11).to(o_ptr.dtype.element_ty))
    lse11 = tl.where(l11 > 0.0, m11 + tl.log(l11), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 11, lse11)
    inv12 = tl.where(l12 > 0.0, 1.0 / l12, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 12) * 512 + d512, (acc12 * inv12).to(o_ptr.dtype.element_ty))
    lse12 = tl.where(l12 > 0.0, m12 + tl.log(l12), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 12, lse12)
    inv13 = tl.where(l13 > 0.0, 1.0 / l13, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 13) * 512 + d512, (acc13 * inv13).to(o_ptr.dtype.element_ty))
    lse13 = tl.where(l13 > 0.0, m13 + tl.log(l13), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 13, lse13)
    inv14 = tl.where(l14 > 0.0, 1.0 / l14, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 14) * 512 + d512, (acc14 * inv14).to(o_ptr.dtype.element_ty))
    lse14 = tl.where(l14 > 0.0, m14 + tl.log(l14), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 14, lse14)
    inv15 = tl.where(l15 > 0.0, 1.0 / l15, 0.0)
    tl.store(o_ptr + (pid64 * H + h_base + 15) * 512 + d512, (acc15 * inv15).to(o_ptr.dtype.element_ty))
    lse15 = tl.where(l15 > 0.0, m15 + tl.log(l15), -float("inf"))
    tl.store(lse_ptr + pid64 * H + h_base + 15, lse15)


def dsa_paged(
    q,
    kv_cache,
    block_table,
    cache_seqlens,
    indices,
    sm_scale=None,
    block_k=16,
):
    q = q.contiguous()
    kv_cache = kv_cache.contiguous()
    block_table = block_table.contiguous()
    cache_seqlens = cache_seqlens.contiguous()
    indices = indices.contiguous()
    B, Sq, H, Dq = q.shape
    NP, PS, row_bytes = kv_cache.shape
    W = block_table.shape[1]
    K = indices.shape[-1]
    assert Dq == 576 and row_bytes == 656, (Dq, row_bytes)
    if sm_scale is None:
        sm_scale = Dq ** -0.5
    dev = q.device
    kv_f32 = kv_cache.view(torch.float32)   # [NP, PS, 164]
    kv_bf16 = kv_cache.view(torch.bfloat16)  # [NP, PS, 328]
    lut = _get_fp8_lut(dev)
    o = torch.empty((B, Sq, H, 512), dtype=q.dtype, device=dev)
    lse = torch.empty((B, Sq, H), dtype=torch.float32, device=dev)
    if H % 16 == 0:
        _dsa_paged_kernel_hb[(B * Sq, H // 16)](
            q, kv_cache, kv_f32, kv_bf16,
            block_table, cache_seqlens, indices, o, lse,
            H, Sq, W, K, int(PS), float(sm_scale),
            BLOCK_K=int(block_k), num_warps=4,
        )
    else:
        grid = (B * Sq, H)
        _dsa_paged_kernel[grid](
            q, kv_cache, kv_f32, kv_bf16, lut,
            block_table, cache_seqlens, indices, o, lse,
            H, Sq, W, K, int(PS), float(sm_scale),
            BLOCK_K=int(block_k), num_warps=4,
        )
    return o, lse


def golden_dsa_paged(q, kv_cache, block_table, cache_seqlens, indices, sm_scale=None):
    """Independent CPU PyTorch float32 reference for paged FP8 DSA decode."""
    B, Sq, H, Dq = q.shape
    NP, PS, row_bytes = kv_cache.shape
    K = indices.shape[-1]
    if sm_scale is None:
        sm_scale = Dq ** -0.5
    flat = kv_cache.reshape(-1, row_bytes)
    outs = []
    lses = []
    for b in range(B):
        cache_len = int(cache_seqlens[b].item())
        pos = indices[b].to(torch.int64)
        valid = (pos >= 0) & (pos < cache_len)
        slot = torch.where(valid, pos, torch.zeros_like(pos))
        page = block_table[b, (slot // PS)].to(torch.int64)
        phys = page * PS + slot % PS
        rows = flat[phys]
        latent = rows[..., :512].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        scales = rows[..., 512:528].contiguous().view(torch.float32)
        value = (latent.reshape(Sq, K, 4, 128) * scales[..., None]).reshape(Sq, K, 512)
        rope = rows[..., 528:656].contiguous().view(torch.bfloat16).to(torch.float32)
        qb = q[b].to(torch.float32)
        key = torch.cat([value, rope], -1)
        scores = torch.einsum("shd,skd->shk", qb, key) * sm_scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        weights = scores.softmax(-1).nan_to_num(0.0)
        out = torch.einsum("shk,skd->shd", weights, value)
        lse = scores.logsumexp(-1)
        outs.append(out)
        lses.append(lse)
    return torch.stack(outs, 0).to(q.dtype), torch.stack(lses, 0)


def _make_case(B, Sq, H, K, NP, PS, W, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(B, Sq, H, 576).to(torch.bfloat16)
    rows = torch.empty(NP, PS, 656, dtype=torch.uint8)
    latent = torch.randn(NP, PS, 4, 128)
    scales = latent.abs().amax(-1).clamp_min(1e-4) / 448.0
    codes = (latent / scales[..., None]).to(torch.float8_e4m3fn)
    rows[..., :512] = codes.reshape(NP, PS, 512).view(torch.uint8)
    rows[..., 512:528] = scales.view(torch.uint8)
    rope = torch.randn(NP, PS, 64).to(torch.bfloat16)
    rows[..., 528:] = rope.view(torch.uint8)
    seq_lens = torch.randint(max(1, W * PS // 2), W * PS + 1, (B,), dtype=torch.int32)
    bt = torch.stack([torch.randperm(NP)[:W] for _ in range(B)], 0).to(torch.int32)
    max_pos = NP * PS
    indices = torch.randint(-1, max_pos, (B, Sq, K), dtype=torch.int32)
    return q, rows, bt, seq_lens, indices


def _check(B, Sq, H, K, NP, PS, W, sm_scale=None, seed=0):
    q, rows, bt, seq_lens, indices = _make_case(B, Sq, H, K, NP, PS, W, seed)
    dev = torch.device("npu")
    got_o, got_lse = dsa_paged(
        q.to(dev), rows.to(dev), bt.to(dev), seq_lens.to(dev), indices.to(dev),
        sm_scale=sm_scale, block_k=16,
    )
    ref_o, ref_lse = golden_dsa_paged(q, rows, bt, seq_lens, indices, sm_scale=sm_scale)
    torch.testing.assert_close(got_o.cpu().float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_lse.cpu(), ref_lse, atol=2e-2, rtol=2e-2)


def run_L0():
    _check(1, 1, 2, 32, 4, 16, 4, seed=1)


def run_L1():
    _check(1, 2, 4, 64, 4, 16, 4, seed=2)
    _check(2, 1, 2, 17, 4, 16, 4, sm_scale=0.05, seed=3)


def run_L2():
    _check(1, 1, 8, 128, 4, 16, 4, seed=4)


def run_boundary():
    _check(1, 1, 2, 1, 2, 16, 2, seed=5)
    q, rows, bt, seq_lens, indices = _make_case(1, 1, 2, 16, 2, 16, 2, seed=6)
    indices.fill_(-1)
    dev = torch.device("npu")
    got_o, got_lse = dsa_paged(
        q.to(dev), rows.to(dev), bt.to(dev), seq_lens.to(dev), indices.to(dev),
    )
    assert float(got_o.cpu().abs().max()) == 0.0
    assert torch.isneginf(got_lse.cpu()).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["L0", "L1", "L2", "boundary", "all"], default="L0")
    args = parser.parse_args()
    table = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    if args.level == "all":
        for fn in table.values():
            fn()
    else:
        table[args.level]()
    print("[PRECISION_PASS]")

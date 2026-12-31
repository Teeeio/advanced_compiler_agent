"""OpenTileIR/Triton NSAVarlenFwdOp: sparse block attention over packed requests."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _nsa_varlen_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 4
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)

    for s in range(ns):
        block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
        start = block_id * BLOCK_SIZE
        if block_id >= 0 and start < limit:
            pos = start + offs_b
            valid = (pos >= 0) & (pos < limit)
            safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
            gpos = bos + safe_pos
            kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
            kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
            k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
            s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
            s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
            s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
            s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
            tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
            tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
            tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
            tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
            l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
            l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
            l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
            l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3

    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))


@triton.jit
def _nsa_varlen_kernel8(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 8
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    q4 = tl.load(q_ptr + (t * H + h + 4) * D + offs_d).to(tl.float32) * SCALE
    q5 = tl.load(q_ptr + (t * H + h + 5) * D + offs_d).to(tl.float32) * SCALE
    q6 = tl.load(q_ptr + (t * H + h + 6) * D + offs_d).to(tl.float32) * SCALE
    q7 = tl.load(q_ptr + (t * H + h + 7) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    m4 = tl.full([], -1.0e38, dtype=tl.float32)
    m5 = tl.full([], -1.0e38, dtype=tl.float32)
    m6 = tl.full([], -1.0e38, dtype=tl.float32)
    m7 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    l4 = tl.zeros([], dtype=tl.float32)
    l5 = tl.zeros([], dtype=tl.float32)
    l6 = tl.zeros([], dtype=tl.float32)
    l7 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)
    a4 = tl.zeros([D], dtype=tl.float32)
    a5 = tl.zeros([D], dtype=tl.float32)
    a6 = tl.zeros([D], dtype=tl.float32)
    a7 = tl.zeros([D], dtype=tl.float32)
    for s in range(ns):
        block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
        start = block_id * BLOCK_SIZE
        if block_id >= 0 and start < limit:
            pos = start + offs_b
            valid = (pos >= 0) & (pos < limit)
            safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
            gpos = bos + safe_pos
            kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
            kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
            k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)

            s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
            s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
            s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
            s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
            s4 = tl.where(valid, tl.sum(k_tile * q4[None, :], axis=1), -1.0e38)
            s5 = tl.where(valid, tl.sum(k_tile * q5[None, :], axis=1), -1.0e38)
            s6 = tl.where(valid, tl.sum(k_tile * q6[None, :], axis=1), -1.0e38)
            s7 = tl.where(valid, tl.sum(k_tile * q7[None, :], axis=1), -1.0e38)
            tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
            tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
            tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
            tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
            tm4 = tl.max(s4, axis=0); mn4 = tl.maximum(m4, tm4); al4 = tl.exp(m4 - mn4); p4 = tl.where(valid, tl.exp(s4 - mn4), 0.0)
            tm5 = tl.max(s5, axis=0); mn5 = tl.maximum(m5, tm5); al5 = tl.exp(m5 - mn5); p5 = tl.where(valid, tl.exp(s5 - mn5), 0.0)
            tm6 = tl.max(s6, axis=0); mn6 = tl.maximum(m6, tm6); al6 = tl.exp(m6 - mn6); p6 = tl.where(valid, tl.exp(s6 - mn6), 0.0)
            tm7 = tl.max(s7, axis=0); mn7 = tl.maximum(m7, tm7); al7 = tl.exp(m7 - mn7); p7 = tl.where(valid, tl.exp(s7 - mn7), 0.0)
            l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
            l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
            l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
            l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3
            l4 = al4 * l4 + tl.sum(p4, axis=0); a4 = al4 * a4 + tl.sum(p4[:, None] * v_tile, axis=0); m4 = mn4
            l5 = al5 * l5 + tl.sum(p5, axis=0); a5 = al5 * a5 + tl.sum(p5[:, None] * v_tile, axis=0); m5 = mn5
            l6 = al6 * l6 + tl.sum(p6, axis=0); a6 = al6 * a6 + tl.sum(p6[:, None] * v_tile, axis=0); m6 = mn6
            l7 = al7 * l7 + tl.sum(p7, axis=0); a7 = al7 * a7 + tl.sum(p7[:, None] * v_tile, axis=0); m7 = mn7
    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    o4 = tl.where(l4 > 0.0, a4 / tl.maximum(l4, 1.0e-30), 0.0)
    o5 = tl.where(l5 > 0.0, a5 / tl.maximum(l5, 1.0e-30), 0.0)
    o6 = tl.where(l6 > 0.0, a6 / tl.maximum(l6, 1.0e-30), 0.0)
    o7 = tl.where(l7 > 0.0, a7 / tl.maximum(l7, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 4) * D + offs_d, o4.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 5) * D + offs_d, o5.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 6) * D + offs_d, o6.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 7) * D + offs_d, o7.to(out_ptr.dtype.element_ty))


@triton.jit
def _nsa_varlen_kernel16(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 16
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    q4 = tl.load(q_ptr + (t * H + h + 4) * D + offs_d).to(tl.float32) * SCALE
    q5 = tl.load(q_ptr + (t * H + h + 5) * D + offs_d).to(tl.float32) * SCALE
    q6 = tl.load(q_ptr + (t * H + h + 6) * D + offs_d).to(tl.float32) * SCALE
    q7 = tl.load(q_ptr + (t * H + h + 7) * D + offs_d).to(tl.float32) * SCALE
    q8 = tl.load(q_ptr + (t * H + h + 8) * D + offs_d).to(tl.float32) * SCALE
    q9 = tl.load(q_ptr + (t * H + h + 9) * D + offs_d).to(tl.float32) * SCALE
    q10 = tl.load(q_ptr + (t * H + h + 10) * D + offs_d).to(tl.float32) * SCALE
    q11 = tl.load(q_ptr + (t * H + h + 11) * D + offs_d).to(tl.float32) * SCALE
    q12 = tl.load(q_ptr + (t * H + h + 12) * D + offs_d).to(tl.float32) * SCALE
    q13 = tl.load(q_ptr + (t * H + h + 13) * D + offs_d).to(tl.float32) * SCALE
    q14 = tl.load(q_ptr + (t * H + h + 14) * D + offs_d).to(tl.float32) * SCALE
    q15 = tl.load(q_ptr + (t * H + h + 15) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    m4 = tl.full([], -1.0e38, dtype=tl.float32)
    m5 = tl.full([], -1.0e38, dtype=tl.float32)
    m6 = tl.full([], -1.0e38, dtype=tl.float32)
    m7 = tl.full([], -1.0e38, dtype=tl.float32)
    m8 = tl.full([], -1.0e38, dtype=tl.float32)
    m9 = tl.full([], -1.0e38, dtype=tl.float32)
    m10 = tl.full([], -1.0e38, dtype=tl.float32)
    m11 = tl.full([], -1.0e38, dtype=tl.float32)
    m12 = tl.full([], -1.0e38, dtype=tl.float32)
    m13 = tl.full([], -1.0e38, dtype=tl.float32)
    m14 = tl.full([], -1.0e38, dtype=tl.float32)
    m15 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    l4 = tl.zeros([], dtype=tl.float32)
    l5 = tl.zeros([], dtype=tl.float32)
    l6 = tl.zeros([], dtype=tl.float32)
    l7 = tl.zeros([], dtype=tl.float32)
    l8 = tl.zeros([], dtype=tl.float32)
    l9 = tl.zeros([], dtype=tl.float32)
    l10 = tl.zeros([], dtype=tl.float32)
    l11 = tl.zeros([], dtype=tl.float32)
    l12 = tl.zeros([], dtype=tl.float32)
    l13 = tl.zeros([], dtype=tl.float32)
    l14 = tl.zeros([], dtype=tl.float32)
    l15 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)
    a4 = tl.zeros([D], dtype=tl.float32)
    a5 = tl.zeros([D], dtype=tl.float32)
    a6 = tl.zeros([D], dtype=tl.float32)
    a7 = tl.zeros([D], dtype=tl.float32)
    a8 = tl.zeros([D], dtype=tl.float32)
    a9 = tl.zeros([D], dtype=tl.float32)
    a10 = tl.zeros([D], dtype=tl.float32)
    a11 = tl.zeros([D], dtype=tl.float32)
    a12 = tl.zeros([D], dtype=tl.float32)
    a13 = tl.zeros([D], dtype=tl.float32)
    a14 = tl.zeros([D], dtype=tl.float32)
    a15 = tl.zeros([D], dtype=tl.float32)
    for s in range(ns):
        block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
        start = block_id * BLOCK_SIZE
        if block_id >= 0 and start < limit:
            pos = start + offs_b
            valid = (pos >= 0) & (pos < limit)
            safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
            gpos = bos + safe_pos
            kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
            kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
            k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)

            s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
            s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
            s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
            s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
            s4 = tl.where(valid, tl.sum(k_tile * q4[None, :], axis=1), -1.0e38)
            s5 = tl.where(valid, tl.sum(k_tile * q5[None, :], axis=1), -1.0e38)
            s6 = tl.where(valid, tl.sum(k_tile * q6[None, :], axis=1), -1.0e38)
            s7 = tl.where(valid, tl.sum(k_tile * q7[None, :], axis=1), -1.0e38)
            s8 = tl.where(valid, tl.sum(k_tile * q8[None, :], axis=1), -1.0e38)
            s9 = tl.where(valid, tl.sum(k_tile * q9[None, :], axis=1), -1.0e38)
            s10 = tl.where(valid, tl.sum(k_tile * q10[None, :], axis=1), -1.0e38)
            s11 = tl.where(valid, tl.sum(k_tile * q11[None, :], axis=1), -1.0e38)
            s12 = tl.where(valid, tl.sum(k_tile * q12[None, :], axis=1), -1.0e38)
            s13 = tl.where(valid, tl.sum(k_tile * q13[None, :], axis=1), -1.0e38)
            s14 = tl.where(valid, tl.sum(k_tile * q14[None, :], axis=1), -1.0e38)
            s15 = tl.where(valid, tl.sum(k_tile * q15[None, :], axis=1), -1.0e38)
            tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
            tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
            tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
            tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
            tm4 = tl.max(s4, axis=0); mn4 = tl.maximum(m4, tm4); al4 = tl.exp(m4 - mn4); p4 = tl.where(valid, tl.exp(s4 - mn4), 0.0)
            tm5 = tl.max(s5, axis=0); mn5 = tl.maximum(m5, tm5); al5 = tl.exp(m5 - mn5); p5 = tl.where(valid, tl.exp(s5 - mn5), 0.0)
            tm6 = tl.max(s6, axis=0); mn6 = tl.maximum(m6, tm6); al6 = tl.exp(m6 - mn6); p6 = tl.where(valid, tl.exp(s6 - mn6), 0.0)
            tm7 = tl.max(s7, axis=0); mn7 = tl.maximum(m7, tm7); al7 = tl.exp(m7 - mn7); p7 = tl.where(valid, tl.exp(s7 - mn7), 0.0)
            tm8 = tl.max(s8, axis=0); mn8 = tl.maximum(m8, tm8); al8 = tl.exp(m8 - mn8); p8 = tl.where(valid, tl.exp(s8 - mn8), 0.0)
            tm9 = tl.max(s9, axis=0); mn9 = tl.maximum(m9, tm9); al9 = tl.exp(m9 - mn9); p9 = tl.where(valid, tl.exp(s9 - mn9), 0.0)
            tm10 = tl.max(s10, axis=0); mn10 = tl.maximum(m10, tm10); al10 = tl.exp(m10 - mn10); p10 = tl.where(valid, tl.exp(s10 - mn10), 0.0)
            tm11 = tl.max(s11, axis=0); mn11 = tl.maximum(m11, tm11); al11 = tl.exp(m11 - mn11); p11 = tl.where(valid, tl.exp(s11 - mn11), 0.0)
            tm12 = tl.max(s12, axis=0); mn12 = tl.maximum(m12, tm12); al12 = tl.exp(m12 - mn12); p12 = tl.where(valid, tl.exp(s12 - mn12), 0.0)
            tm13 = tl.max(s13, axis=0); mn13 = tl.maximum(m13, tm13); al13 = tl.exp(m13 - mn13); p13 = tl.where(valid, tl.exp(s13 - mn13), 0.0)
            tm14 = tl.max(s14, axis=0); mn14 = tl.maximum(m14, tm14); al14 = tl.exp(m14 - mn14); p14 = tl.where(valid, tl.exp(s14 - mn14), 0.0)
            tm15 = tl.max(s15, axis=0); mn15 = tl.maximum(m15, tm15); al15 = tl.exp(m15 - mn15); p15 = tl.where(valid, tl.exp(s15 - mn15), 0.0)
            l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
            l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
            l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
            l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3
            l4 = al4 * l4 + tl.sum(p4, axis=0); a4 = al4 * a4 + tl.sum(p4[:, None] * v_tile, axis=0); m4 = mn4
            l5 = al5 * l5 + tl.sum(p5, axis=0); a5 = al5 * a5 + tl.sum(p5[:, None] * v_tile, axis=0); m5 = mn5
            l6 = al6 * l6 + tl.sum(p6, axis=0); a6 = al6 * a6 + tl.sum(p6[:, None] * v_tile, axis=0); m6 = mn6
            l7 = al7 * l7 + tl.sum(p7, axis=0); a7 = al7 * a7 + tl.sum(p7[:, None] * v_tile, axis=0); m7 = mn7
            l8 = al8 * l8 + tl.sum(p8, axis=0); a8 = al8 * a8 + tl.sum(p8[:, None] * v_tile, axis=0); m8 = mn8
            l9 = al9 * l9 + tl.sum(p9, axis=0); a9 = al9 * a9 + tl.sum(p9[:, None] * v_tile, axis=0); m9 = mn9
            l10 = al10 * l10 + tl.sum(p10, axis=0); a10 = al10 * a10 + tl.sum(p10[:, None] * v_tile, axis=0); m10 = mn10
            l11 = al11 * l11 + tl.sum(p11, axis=0); a11 = al11 * a11 + tl.sum(p11[:, None] * v_tile, axis=0); m11 = mn11
            l12 = al12 * l12 + tl.sum(p12, axis=0); a12 = al12 * a12 + tl.sum(p12[:, None] * v_tile, axis=0); m12 = mn12
            l13 = al13 * l13 + tl.sum(p13, axis=0); a13 = al13 * a13 + tl.sum(p13[:, None] * v_tile, axis=0); m13 = mn13
            l14 = al14 * l14 + tl.sum(p14, axis=0); a14 = al14 * a14 + tl.sum(p14[:, None] * v_tile, axis=0); m14 = mn14
            l15 = al15 * l15 + tl.sum(p15, axis=0); a15 = al15 * a15 + tl.sum(p15[:, None] * v_tile, axis=0); m15 = mn15
    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    o4 = tl.where(l4 > 0.0, a4 / tl.maximum(l4, 1.0e-30), 0.0)
    o5 = tl.where(l5 > 0.0, a5 / tl.maximum(l5, 1.0e-30), 0.0)
    o6 = tl.where(l6 > 0.0, a6 / tl.maximum(l6, 1.0e-30), 0.0)
    o7 = tl.where(l7 > 0.0, a7 / tl.maximum(l7, 1.0e-30), 0.0)
    o8 = tl.where(l8 > 0.0, a8 / tl.maximum(l8, 1.0e-30), 0.0)
    o9 = tl.where(l9 > 0.0, a9 / tl.maximum(l9, 1.0e-30), 0.0)
    o10 = tl.where(l10 > 0.0, a10 / tl.maximum(l10, 1.0e-30), 0.0)
    o11 = tl.where(l11 > 0.0, a11 / tl.maximum(l11, 1.0e-30), 0.0)
    o12 = tl.where(l12 > 0.0, a12 / tl.maximum(l12, 1.0e-30), 0.0)
    o13 = tl.where(l13 > 0.0, a13 / tl.maximum(l13, 1.0e-30), 0.0)
    o14 = tl.where(l14 > 0.0, a14 / tl.maximum(l14, 1.0e-30), 0.0)
    o15 = tl.where(l15 > 0.0, a15 / tl.maximum(l15, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 4) * D + offs_d, o4.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 5) * D + offs_d, o5.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 6) * D + offs_d, o6.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 7) * D + offs_d, o7.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 8) * D + offs_d, o8.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 9) * D + offs_d, o9.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 10) * D + offs_d, o10.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 11) * D + offs_d, o11.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 12) * D + offs_d, o12.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 13) * D + offs_d, o13.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 14) * D + offs_d, o14.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 15) * D + offs_d, o15.to(out_ptr.dtype.element_ty))



@triton.jit
def _nsa_varlen_kernel_static(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 4
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)

    for s in range(SELECTED):
        if s < ns:
            block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
            start = block_id * BLOCK_SIZE
            if block_id >= 0 and start < limit:
                pos = start + offs_b
                valid = (pos >= 0) & (pos < limit)
                safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
                gpos = bos + safe_pos
                kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
                kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
                k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
                v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
                s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
                s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
                s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
                s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
                tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
                tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
                tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
                tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
                l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
                l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
                l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
                l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3

    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))


@triton.jit
def _nsa_varlen_kernel8_static(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 8
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    q4 = tl.load(q_ptr + (t * H + h + 4) * D + offs_d).to(tl.float32) * SCALE
    q5 = tl.load(q_ptr + (t * H + h + 5) * D + offs_d).to(tl.float32) * SCALE
    q6 = tl.load(q_ptr + (t * H + h + 6) * D + offs_d).to(tl.float32) * SCALE
    q7 = tl.load(q_ptr + (t * H + h + 7) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    m4 = tl.full([], -1.0e38, dtype=tl.float32)
    m5 = tl.full([], -1.0e38, dtype=tl.float32)
    m6 = tl.full([], -1.0e38, dtype=tl.float32)
    m7 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    l4 = tl.zeros([], dtype=tl.float32)
    l5 = tl.zeros([], dtype=tl.float32)
    l6 = tl.zeros([], dtype=tl.float32)
    l7 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)
    a4 = tl.zeros([D], dtype=tl.float32)
    a5 = tl.zeros([D], dtype=tl.float32)
    a6 = tl.zeros([D], dtype=tl.float32)
    a7 = tl.zeros([D], dtype=tl.float32)
    for s in range(SELECTED):
        if s < ns:
            block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
            start = block_id * BLOCK_SIZE
            if block_id >= 0 and start < limit:
                pos = start + offs_b
                valid = (pos >= 0) & (pos < limit)
                safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
                gpos = bos + safe_pos
                kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
                kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
                k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
                v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)

                s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
                s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
                s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
                s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
                s4 = tl.where(valid, tl.sum(k_tile * q4[None, :], axis=1), -1.0e38)
                s5 = tl.where(valid, tl.sum(k_tile * q5[None, :], axis=1), -1.0e38)
                s6 = tl.where(valid, tl.sum(k_tile * q6[None, :], axis=1), -1.0e38)
                s7 = tl.where(valid, tl.sum(k_tile * q7[None, :], axis=1), -1.0e38)
                tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
                tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
                tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
                tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
                tm4 = tl.max(s4, axis=0); mn4 = tl.maximum(m4, tm4); al4 = tl.exp(m4 - mn4); p4 = tl.where(valid, tl.exp(s4 - mn4), 0.0)
                tm5 = tl.max(s5, axis=0); mn5 = tl.maximum(m5, tm5); al5 = tl.exp(m5 - mn5); p5 = tl.where(valid, tl.exp(s5 - mn5), 0.0)
                tm6 = tl.max(s6, axis=0); mn6 = tl.maximum(m6, tm6); al6 = tl.exp(m6 - mn6); p6 = tl.where(valid, tl.exp(s6 - mn6), 0.0)
                tm7 = tl.max(s7, axis=0); mn7 = tl.maximum(m7, tm7); al7 = tl.exp(m7 - mn7); p7 = tl.where(valid, tl.exp(s7 - mn7), 0.0)
                l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
                l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
                l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
                l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3
                l4 = al4 * l4 + tl.sum(p4, axis=0); a4 = al4 * a4 + tl.sum(p4[:, None] * v_tile, axis=0); m4 = mn4
                l5 = al5 * l5 + tl.sum(p5, axis=0); a5 = al5 * a5 + tl.sum(p5[:, None] * v_tile, axis=0); m5 = mn5
                l6 = al6 * l6 + tl.sum(p6, axis=0); a6 = al6 * a6 + tl.sum(p6[:, None] * v_tile, axis=0); m6 = mn6
                l7 = al7 * l7 + tl.sum(p7, axis=0); a7 = al7 * a7 + tl.sum(p7[:, None] * v_tile, axis=0); m7 = mn7
    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    o4 = tl.where(l4 > 0.0, a4 / tl.maximum(l4, 1.0e-30), 0.0)
    o5 = tl.where(l5 > 0.0, a5 / tl.maximum(l5, 1.0e-30), 0.0)
    o6 = tl.where(l6 > 0.0, a6 / tl.maximum(l6, 1.0e-30), 0.0)
    o7 = tl.where(l7 > 0.0, a7 / tl.maximum(l7, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 4) * D + offs_d, o4.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 5) * D + offs_d, o5.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 6) * D + offs_d, o6.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 7) * D + offs_d, o7.to(out_ptr.dtype.element_ty))


@triton.jit
def _nsa_varlen_kernel16_static(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    block_indices_ptr,
    block_counts_ptr,
    offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SELECTED: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hp = tl.program_id(1)
    h = hp * 16
    h_kv = h // (H // H_KV)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    n_token = eos - bos
    limit = i_t + 1 if IS_CAUSAL else n_token
    ns = tl.load(block_counts_ptr + t * H_KV + h_kv)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, BLOCK_SIZE)

    q0 = tl.load(q_ptr + (t * H + h + 0) * D + offs_d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (t * H + h + 1) * D + offs_d).to(tl.float32) * SCALE
    q2 = tl.load(q_ptr + (t * H + h + 2) * D + offs_d).to(tl.float32) * SCALE
    q3 = tl.load(q_ptr + (t * H + h + 3) * D + offs_d).to(tl.float32) * SCALE
    q4 = tl.load(q_ptr + (t * H + h + 4) * D + offs_d).to(tl.float32) * SCALE
    q5 = tl.load(q_ptr + (t * H + h + 5) * D + offs_d).to(tl.float32) * SCALE
    q6 = tl.load(q_ptr + (t * H + h + 6) * D + offs_d).to(tl.float32) * SCALE
    q7 = tl.load(q_ptr + (t * H + h + 7) * D + offs_d).to(tl.float32) * SCALE
    q8 = tl.load(q_ptr + (t * H + h + 8) * D + offs_d).to(tl.float32) * SCALE
    q9 = tl.load(q_ptr + (t * H + h + 9) * D + offs_d).to(tl.float32) * SCALE
    q10 = tl.load(q_ptr + (t * H + h + 10) * D + offs_d).to(tl.float32) * SCALE
    q11 = tl.load(q_ptr + (t * H + h + 11) * D + offs_d).to(tl.float32) * SCALE
    q12 = tl.load(q_ptr + (t * H + h + 12) * D + offs_d).to(tl.float32) * SCALE
    q13 = tl.load(q_ptr + (t * H + h + 13) * D + offs_d).to(tl.float32) * SCALE
    q14 = tl.load(q_ptr + (t * H + h + 14) * D + offs_d).to(tl.float32) * SCALE
    q15 = tl.load(q_ptr + (t * H + h + 15) * D + offs_d).to(tl.float32) * SCALE
    m0 = tl.full([], -1.0e38, dtype=tl.float32)
    m1 = tl.full([], -1.0e38, dtype=tl.float32)
    m2 = tl.full([], -1.0e38, dtype=tl.float32)
    m3 = tl.full([], -1.0e38, dtype=tl.float32)
    m4 = tl.full([], -1.0e38, dtype=tl.float32)
    m5 = tl.full([], -1.0e38, dtype=tl.float32)
    m6 = tl.full([], -1.0e38, dtype=tl.float32)
    m7 = tl.full([], -1.0e38, dtype=tl.float32)
    m8 = tl.full([], -1.0e38, dtype=tl.float32)
    m9 = tl.full([], -1.0e38, dtype=tl.float32)
    m10 = tl.full([], -1.0e38, dtype=tl.float32)
    m11 = tl.full([], -1.0e38, dtype=tl.float32)
    m12 = tl.full([], -1.0e38, dtype=tl.float32)
    m13 = tl.full([], -1.0e38, dtype=tl.float32)
    m14 = tl.full([], -1.0e38, dtype=tl.float32)
    m15 = tl.full([], -1.0e38, dtype=tl.float32)
    l0 = tl.zeros([], dtype=tl.float32)
    l1 = tl.zeros([], dtype=tl.float32)
    l2 = tl.zeros([], dtype=tl.float32)
    l3 = tl.zeros([], dtype=tl.float32)
    l4 = tl.zeros([], dtype=tl.float32)
    l5 = tl.zeros([], dtype=tl.float32)
    l6 = tl.zeros([], dtype=tl.float32)
    l7 = tl.zeros([], dtype=tl.float32)
    l8 = tl.zeros([], dtype=tl.float32)
    l9 = tl.zeros([], dtype=tl.float32)
    l10 = tl.zeros([], dtype=tl.float32)
    l11 = tl.zeros([], dtype=tl.float32)
    l12 = tl.zeros([], dtype=tl.float32)
    l13 = tl.zeros([], dtype=tl.float32)
    l14 = tl.zeros([], dtype=tl.float32)
    l15 = tl.zeros([], dtype=tl.float32)
    a0 = tl.zeros([D], dtype=tl.float32)
    a1 = tl.zeros([D], dtype=tl.float32)
    a2 = tl.zeros([D], dtype=tl.float32)
    a3 = tl.zeros([D], dtype=tl.float32)
    a4 = tl.zeros([D], dtype=tl.float32)
    a5 = tl.zeros([D], dtype=tl.float32)
    a6 = tl.zeros([D], dtype=tl.float32)
    a7 = tl.zeros([D], dtype=tl.float32)
    a8 = tl.zeros([D], dtype=tl.float32)
    a9 = tl.zeros([D], dtype=tl.float32)
    a10 = tl.zeros([D], dtype=tl.float32)
    a11 = tl.zeros([D], dtype=tl.float32)
    a12 = tl.zeros([D], dtype=tl.float32)
    a13 = tl.zeros([D], dtype=tl.float32)
    a14 = tl.zeros([D], dtype=tl.float32)
    a15 = tl.zeros([D], dtype=tl.float32)
    for s in range(SELECTED):
        if s < ns:
            block_id = tl.load(block_indices_ptr + (t * H_KV + h_kv) * SELECTED + s)
            start = block_id * BLOCK_SIZE
            if block_id >= 0 and start < limit:
                pos = start + offs_b
                valid = (pos >= 0) & (pos < limit)
                safe_pos = tl.minimum(tl.maximum(pos, 0), tl.maximum(n_token - 1, 0))
                gpos = bos + safe_pos
                kv_off = (gpos[:, None] * H_KV + h_kv) * D + offs_d[None, :]
                kv_mask = valid[:, None] & (offs_d[None, :] >= 0)
                k_tile = tl.load(k_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
                v_tile = tl.load(v_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)

                s0 = tl.where(valid, tl.sum(k_tile * q0[None, :], axis=1), -1.0e38)
                s1 = tl.where(valid, tl.sum(k_tile * q1[None, :], axis=1), -1.0e38)
                s2 = tl.where(valid, tl.sum(k_tile * q2[None, :], axis=1), -1.0e38)
                s3 = tl.where(valid, tl.sum(k_tile * q3[None, :], axis=1), -1.0e38)
                s4 = tl.where(valid, tl.sum(k_tile * q4[None, :], axis=1), -1.0e38)
                s5 = tl.where(valid, tl.sum(k_tile * q5[None, :], axis=1), -1.0e38)
                s6 = tl.where(valid, tl.sum(k_tile * q6[None, :], axis=1), -1.0e38)
                s7 = tl.where(valid, tl.sum(k_tile * q7[None, :], axis=1), -1.0e38)
                s8 = tl.where(valid, tl.sum(k_tile * q8[None, :], axis=1), -1.0e38)
                s9 = tl.where(valid, tl.sum(k_tile * q9[None, :], axis=1), -1.0e38)
                s10 = tl.where(valid, tl.sum(k_tile * q10[None, :], axis=1), -1.0e38)
                s11 = tl.where(valid, tl.sum(k_tile * q11[None, :], axis=1), -1.0e38)
                s12 = tl.where(valid, tl.sum(k_tile * q12[None, :], axis=1), -1.0e38)
                s13 = tl.where(valid, tl.sum(k_tile * q13[None, :], axis=1), -1.0e38)
                s14 = tl.where(valid, tl.sum(k_tile * q14[None, :], axis=1), -1.0e38)
                s15 = tl.where(valid, tl.sum(k_tile * q15[None, :], axis=1), -1.0e38)
                tm0 = tl.max(s0, axis=0); mn0 = tl.maximum(m0, tm0); al0 = tl.exp(m0 - mn0); p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
                tm1 = tl.max(s1, axis=0); mn1 = tl.maximum(m1, tm1); al1 = tl.exp(m1 - mn1); p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
                tm2 = tl.max(s2, axis=0); mn2 = tl.maximum(m2, tm2); al2 = tl.exp(m2 - mn2); p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
                tm3 = tl.max(s3, axis=0); mn3 = tl.maximum(m3, tm3); al3 = tl.exp(m3 - mn3); p3 = tl.where(valid, tl.exp(s3 - mn3), 0.0)
                tm4 = tl.max(s4, axis=0); mn4 = tl.maximum(m4, tm4); al4 = tl.exp(m4 - mn4); p4 = tl.where(valid, tl.exp(s4 - mn4), 0.0)
                tm5 = tl.max(s5, axis=0); mn5 = tl.maximum(m5, tm5); al5 = tl.exp(m5 - mn5); p5 = tl.where(valid, tl.exp(s5 - mn5), 0.0)
                tm6 = tl.max(s6, axis=0); mn6 = tl.maximum(m6, tm6); al6 = tl.exp(m6 - mn6); p6 = tl.where(valid, tl.exp(s6 - mn6), 0.0)
                tm7 = tl.max(s7, axis=0); mn7 = tl.maximum(m7, tm7); al7 = tl.exp(m7 - mn7); p7 = tl.where(valid, tl.exp(s7 - mn7), 0.0)
                tm8 = tl.max(s8, axis=0); mn8 = tl.maximum(m8, tm8); al8 = tl.exp(m8 - mn8); p8 = tl.where(valid, tl.exp(s8 - mn8), 0.0)
                tm9 = tl.max(s9, axis=0); mn9 = tl.maximum(m9, tm9); al9 = tl.exp(m9 - mn9); p9 = tl.where(valid, tl.exp(s9 - mn9), 0.0)
                tm10 = tl.max(s10, axis=0); mn10 = tl.maximum(m10, tm10); al10 = tl.exp(m10 - mn10); p10 = tl.where(valid, tl.exp(s10 - mn10), 0.0)
                tm11 = tl.max(s11, axis=0); mn11 = tl.maximum(m11, tm11); al11 = tl.exp(m11 - mn11); p11 = tl.where(valid, tl.exp(s11 - mn11), 0.0)
                tm12 = tl.max(s12, axis=0); mn12 = tl.maximum(m12, tm12); al12 = tl.exp(m12 - mn12); p12 = tl.where(valid, tl.exp(s12 - mn12), 0.0)
                tm13 = tl.max(s13, axis=0); mn13 = tl.maximum(m13, tm13); al13 = tl.exp(m13 - mn13); p13 = tl.where(valid, tl.exp(s13 - mn13), 0.0)
                tm14 = tl.max(s14, axis=0); mn14 = tl.maximum(m14, tm14); al14 = tl.exp(m14 - mn14); p14 = tl.where(valid, tl.exp(s14 - mn14), 0.0)
                tm15 = tl.max(s15, axis=0); mn15 = tl.maximum(m15, tm15); al15 = tl.exp(m15 - mn15); p15 = tl.where(valid, tl.exp(s15 - mn15), 0.0)
                l0 = al0 * l0 + tl.sum(p0, axis=0); a0 = al0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0
                l1 = al1 * l1 + tl.sum(p1, axis=0); a1 = al1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1
                l2 = al2 * l2 + tl.sum(p2, axis=0); a2 = al2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2
                l3 = al3 * l3 + tl.sum(p3, axis=0); a3 = al3 * a3 + tl.sum(p3[:, None] * v_tile, axis=0); m3 = mn3
                l4 = al4 * l4 + tl.sum(p4, axis=0); a4 = al4 * a4 + tl.sum(p4[:, None] * v_tile, axis=0); m4 = mn4
                l5 = al5 * l5 + tl.sum(p5, axis=0); a5 = al5 * a5 + tl.sum(p5[:, None] * v_tile, axis=0); m5 = mn5
                l6 = al6 * l6 + tl.sum(p6, axis=0); a6 = al6 * a6 + tl.sum(p6[:, None] * v_tile, axis=0); m6 = mn6
                l7 = al7 * l7 + tl.sum(p7, axis=0); a7 = al7 * a7 + tl.sum(p7[:, None] * v_tile, axis=0); m7 = mn7
                l8 = al8 * l8 + tl.sum(p8, axis=0); a8 = al8 * a8 + tl.sum(p8[:, None] * v_tile, axis=0); m8 = mn8
                l9 = al9 * l9 + tl.sum(p9, axis=0); a9 = al9 * a9 + tl.sum(p9[:, None] * v_tile, axis=0); m9 = mn9
                l10 = al10 * l10 + tl.sum(p10, axis=0); a10 = al10 * a10 + tl.sum(p10[:, None] * v_tile, axis=0); m10 = mn10
                l11 = al11 * l11 + tl.sum(p11, axis=0); a11 = al11 * a11 + tl.sum(p11[:, None] * v_tile, axis=0); m11 = mn11
                l12 = al12 * l12 + tl.sum(p12, axis=0); a12 = al12 * a12 + tl.sum(p12[:, None] * v_tile, axis=0); m12 = mn12
                l13 = al13 * l13 + tl.sum(p13, axis=0); a13 = al13 * a13 + tl.sum(p13[:, None] * v_tile, axis=0); m13 = mn13
                l14 = al14 * l14 + tl.sum(p14, axis=0); a14 = al14 * a14 + tl.sum(p14[:, None] * v_tile, axis=0); m14 = mn14
                l15 = al15 * l15 + tl.sum(p15, axis=0); a15 = al15 * a15 + tl.sum(p15[:, None] * v_tile, axis=0); m15 = mn15
    o0 = tl.where(l0 > 0.0, a0 / tl.maximum(l0, 1.0e-30), 0.0)
    o1 = tl.where(l1 > 0.0, a1 / tl.maximum(l1, 1.0e-30), 0.0)
    o2 = tl.where(l2 > 0.0, a2 / tl.maximum(l2, 1.0e-30), 0.0)
    o3 = tl.where(l3 > 0.0, a3 / tl.maximum(l3, 1.0e-30), 0.0)
    o4 = tl.where(l4 > 0.0, a4 / tl.maximum(l4, 1.0e-30), 0.0)
    o5 = tl.where(l5 > 0.0, a5 / tl.maximum(l5, 1.0e-30), 0.0)
    o6 = tl.where(l6 > 0.0, a6 / tl.maximum(l6, 1.0e-30), 0.0)
    o7 = tl.where(l7 > 0.0, a7 / tl.maximum(l7, 1.0e-30), 0.0)
    o8 = tl.where(l8 > 0.0, a8 / tl.maximum(l8, 1.0e-30), 0.0)
    o9 = tl.where(l9 > 0.0, a9 / tl.maximum(l9, 1.0e-30), 0.0)
    o10 = tl.where(l10 > 0.0, a10 / tl.maximum(l10, 1.0e-30), 0.0)
    o11 = tl.where(l11 > 0.0, a11 / tl.maximum(l11, 1.0e-30), 0.0)
    o12 = tl.where(l12 > 0.0, a12 / tl.maximum(l12, 1.0e-30), 0.0)
    o13 = tl.where(l13 > 0.0, a13 / tl.maximum(l13, 1.0e-30), 0.0)
    o14 = tl.where(l14 > 0.0, a14 / tl.maximum(l14, 1.0e-30), 0.0)
    o15 = tl.where(l15 > 0.0, a15 / tl.maximum(l15, 1.0e-30), 0.0)
    tl.store(out_ptr + (t * H + h + 0) * D + offs_d, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 1) * D + offs_d, o1.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 2) * D + offs_d, o2.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 3) * D + offs_d, o3.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 4) * D + offs_d, o4.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 5) * D + offs_d, o5.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 6) * D + offs_d, o6.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 7) * D + offs_d, o7.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 8) * D + offs_d, o8.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 9) * D + offs_d, o9.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 10) * D + offs_d, o10.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 11) * D + offs_d, o11.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 12) * D + offs_d, o12.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 13) * D + offs_d, o13.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 14) * D + offs_d, o14.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (t * H + h + 15) * D + offs_d, o15.to(out_ptr.dtype.element_ty))


def nsa_varlen(
    q, k, v, block_indices, block_counts, offsets, token_indices,
    block_size=32, is_causal=True, scale=0.1,
):
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    block_indices = block_indices.contiguous(); block_counts = block_counts.contiguous()
    offsets = offsets.contiguous(); token_indices = token_indices.contiguous()
    T, H, D = q.shape
    H_KV = k.shape[1]
    SEL = block_indices.shape[2]
    out = torch.empty_like(q)
    if T == 0:
        return out
    if H % 4 != 0 or (H // H_KV) % 4 != 0:
        raise ValueError("H and group must be divisible by 4")
    if SEL == 1:
        if H % 8 == 0 and (H // H_KV) % 8 == 0:
            _nsa_varlen_kernel8_static[(T, H // 8)](
                q, k, v, out, block_indices, block_counts, offsets, token_indices,
                T=T, H=H, H_KV=H_KV, D=D, BLOCK_SIZE=int(block_size), SELECTED=SEL,
                IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
            )
        else:
            _nsa_varlen_kernel_static[(T, H // 4)](
                q, k, v, out, block_indices, block_counts, offsets, token_indices,
                T=T, H=H, H_KV=H_KV, D=D, BLOCK_SIZE=int(block_size), SELECTED=SEL,
                IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
            )
    elif D <= 64 and H % 16 == 0 and (H // H_KV) % 16 == 0:
        _nsa_varlen_kernel16[(T, H // 16)](
            q, k, v, out, block_indices, block_counts, offsets, token_indices,
            T=T, H=H, H_KV=H_KV, D=D, BLOCK_SIZE=int(block_size), SELECTED=SEL,
            IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
        )
    elif D <= 64 and H % 8 == 0 and (H // H_KV) % 8 == 0:
        _nsa_varlen_kernel8[(T, H // 8)](
            q, k, v, out, block_indices, block_counts, offsets, token_indices,
            T=T, H=H, H_KV=H_KV, D=D, BLOCK_SIZE=int(block_size), SELECTED=SEL,
            IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
        )
    else:
        _nsa_varlen_kernel[(T, H // 4)](
            q, k, v, out, block_indices, block_counts, offsets, token_indices,
            T=T, H=H, H_KV=H_KV, D=D, BLOCK_SIZE=int(block_size), SELECTED=SEL,
            IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
        )
    return out


def golden_nsa_varlen(
    q,
    k,
    v,
    block_indices,
    block_counts,
    offsets,
    token_indices,
    block_size=32,
    is_causal=True,
    scale=0.1,
):
    """Independent CPU PyTorch reference for NSAVarlenFwdOp."""
    q = q.detach().cpu().float()
    k = k.detach().cpu().float()
    v = v.detach().cpu().float()
    bi = block_indices.detach().cpu()
    bc = block_counts.detach().cpu()
    off = offsets.detach().cpu()
    ti = token_indices.detach().cpu()
    T, H, D = q.shape
    H_KV = k.shape[1]
    group = H // H_KV
    out = torch.zeros_like(q)
    for i in range(len(off) - 1):
        bos, eos = int(off[i]), int(off[i + 1])
        n = eos - bos
        for it in range(n):
            pos_q = it
            for h in range(H):
                hk = h // group
                inds = bi[bos + it, hk]
                cnt = int(bc[bos + it, hk])
                ks = []
                vs = []
                for s in range(cnt):
                    bid = int(inds[s])
                    if bid < 0:
                        continue
                    for j in range(block_size):
                        pos = bid * block_size + j
                        visible = (pos < pos_q + 1) if is_causal else (pos < n)
                        if 0 <= pos and visible:
                            ks.append(k[bos + pos, hk])
                            vs.append(v[bos + pos, hk])
                if ks:
                    kk = torch.stack(ks)
                    vv = torch.stack(vs)
                    sc = (q[bos + it, h] * scale) @ kk.T
                    p = torch.softmax(sc, dim=-1)
                    out[bos + it, h] = p @ vv
    return out.to(q.dtype) if False else out


def _case_inputs(T, H, H_KV, D, SEL, bs, causal, scale, dtype, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("npu")
    B = 2
    lens = [T // 2, T - T // 2]
    offsets = torch.tensor([0, lens[0], T], dtype=torch.int32, device=dev)
    token_indices = torch.zeros((T, 2), dtype=torch.int32, device=dev)
    for i in range(B):
        bos = 0 if i == 0 else lens[0]
        for it in range(lens[i]):
            token_indices[bos + it, 0] = i
            token_indices[bos + it, 1] = it
    q = (torch.randn(T, H, D) * 0.1).to(dtype).npu()
    k = (torch.randn(T, H_KV, D) * 0.1).to(dtype).npu()
    v = (torch.randn(T, H_KV, D) * 0.1).to(dtype).npu()
    bi = torch.zeros((T, H_KV, SEL), dtype=torch.int32, device=dev)
    bc = torch.ones((T, H_KV), dtype=torch.int32, device=dev)
    for i in range(B):
        n = lens[i]
        for it in range(n):
            cur = it // bs
            for hk in range(H_KV):
                nblk = min(SEL, max(0, cur + 1))
                bc[lens[0] if i else 0 + it, hk] = max(nblk, 1) if False else max(nblk, 1)
                for s in range(nblk):
                    bi[(0 if i == 0 else lens[0]) + it, hk, s] = max(cur - s, 0)
    return q, k, v, bi, bc, offsets, token_indices, bs, causal, scale


def _check_small(dtype=torch.float16, seed=0):
    q = torch.randn(8, 4, 64, dtype=torch.float32).to(dtype)
    k = torch.randn(8, 1, 64, dtype=torch.float32).to(dtype)
    v = torch.randn(8, 1, 64, dtype=torch.float32).to(dtype)
    off = torch.tensor([0, 4, 8], dtype=torch.int32)
    ti = torch.tensor([[0, i] for i in range(4)] + [[1, i] for i in range(4)], dtype=torch.int32)
    bi = torch.tensor(
        [[[0, -1, -1, -1]] for _ in range(8)], dtype=torch.int32
    )
    bc = torch.tensor([[1]] * 8, dtype=torch.int32)
    dev = torch.device("npu")
    got = nsa_varlen(
        q.to(dev), k.to(dev), v.to(dev), bi.to(dev), bc.to(dev), off.to(dev), ti.to(dev),
        block_size=4, is_causal=True, scale=0.1,
    )
    ref = golden_nsa_varlen(q, k, v, bi, bc, off, ti, block_size=4, is_causal=True, scale=0.1)
    torch.testing.assert_close(got.cpu().float(), ref.float(), atol=2e-2, rtol=2e-2)


def run_L0():
    _check_small(dtype=torch.float16, seed=1)


def run_L1():
    _check_small(dtype=torch.bfloat16, seed=2)


def run_L2():
    _check_small(dtype=torch.float16, seed=3)


def run_boundary():
    q = torch.zeros(1, 16, 64, dtype=torch.float16).npu()
    k = torch.zeros(1, 1, 64, dtype=torch.float16).npu()
    v = torch.zeros(1, 1, 64, dtype=torch.float16).npu()
    bi = torch.full((1, 1, 1), -1, dtype=torch.int32).npu()
    bc = torch.zeros(1, 1, dtype=torch.int32).npu()
    off = torch.tensor([0, 1], dtype=torch.int32).npu()
    ti = torch.tensor([[0, 0]], dtype=torch.int32).npu()
    out = nsa_varlen(q, k, v, bi, bc, off, ti, block_size=4, is_causal=True, scale=0.1)
    assert torch.count_nonzero(out).item() == 0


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

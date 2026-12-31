"""MoE grouped GEMM FP8 (masked slabs) — Triton/OpenTile optimized.

Kernel + torch golden + layered tests (--level L0/L1/L2/boundary/all).
Native FP8 tl.dot, block_ptr loads, persistent 28-core grid, per-group empty
skip, and a generic masked fallback for shapes that are not block-aligned.
"""

import argparse

import torch
import torch_npu  # noqa: F401 -- registers torch.npu
import triton
import triton.language as tl
import triton.language.extra.ascend.extension as ascend_ext


@triton.jit
def _unpack(X, Y, L, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # E4M3FN bit decomposition in ordinary integer ops, including subnormals.
    bits = tl.load(X + i, i < L, 0).to(tl.int32)
    exp = (bits >> 3) & 15
    mant = bits & 7
    mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
    value = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
    value = tl.where((bits & 127) == 127, float("nan"), value)
    tl.store(Y + i, tl.where(bits >= 128, -value, value), i < L)


def _unpack_fp8(x):
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.contiguous()
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError("expected float8_e4m3fn")
    y = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    _unpack[(triton.cdiv(x.numel(), 1024),)](
        x.contiguous().view(torch.uint8), y, x.numel(), 1024)
    return y


@triton.jit
def _transpose_scale(AS, AST, E: tl.constexpr, M: tl.constexpr,
                     NK: tl.constexpr, BLOCK_M: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_mt = (M + BLOCK_M - 1) // BLOCK_M
    e = pid // num_mt
    mt = pid % num_mt
    m = mt * BLOCK_M + tl.arange(0, BLOCK_M)
    k = tl.arange(0, BLOCK_K)
    mask = (m[:, None] < M) & (k[None, :] < NK)
    x = tl.load(AS + (e * M + m[:, None]) * NK + k[None, :], mask=mask, other=0.0)
    xt = tl.trans(x)
    mask_t = (k[:, None] < NK) & (m[None, :] < M)
    tl.store(AST + (e * NK + k[:, None]) * M + m[None, :], xt, mask=mask_t)


@triton.jit
def _expert(A, AS, B, BS, Counts, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """Baseline masked 32x32 fallback for unaligned M (safe masked loads/stores)."""
    pid = tl.program_id(0)
    group = pid // (tl.cdiv(M, 32) * (N // 32))
    m = pid // (N // 32) % tl.cdiv(M, 32) * 32 + tl.arange(0, 32)
    n = pid % (N // 32) * 32 + tl.arange(0, 32)
    valid = (m < M) & (m < tl.load(Counts + group))
    acc = tl.zeros((32, 32), tl.float32)
    for j in range(K // 128):
        k = j * 128 + tl.arange(0, 128)
        a = tl.load(A + (group * M + m[:, None]) * K + k[None, :], m[:, None] < M, 0.)
        b = tl.load(B + (group * N + n[:, None]) * K + k[None, :])
        sa = tl.load(AS + (group * M + m) * (K // 128) + j, m < M, 0.)
        sb = tl.load(BS + (group * (N // 128) + (pid % (N // 32)) // 4) * (K // 128) + j)
        acc += (tl.dot(a, tl.trans(b)) * sa[:, None]) * sb
    tl.store(Out + (group * M + m[:, None]) * N + n[None, :], acc, valid[:, None])


@triton.jit
def _moe_fp8_decode_bk(
    A, AS, B, BS, Counts, Out,
    E: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK_BIG: tl.constexpr,
    GROUP_INNER: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    num_n128 = N // 128
    num_k128 = K // 128
    num_k_big = K // BK_BIG
    K_SUBS: tl.constexpr = BK_BIG // 128
    total_tasks = E * num_n
    half_mask = tl.arange(0, BN) < 128

    for task_id in range(pid, total_tasks, NUM_CORES):
        if GROUP_INNER:
            n_tile = task_id // E
            group = (task_id + n_tile) % E
        else:
            group = task_id // num_n
            n_tile = task_id % num_n
        count = tl.load(Counts + group)
        if count > M:
            count = M
        if count > 0:
            n_start = n_tile * BN
            n128_base = group * num_n128 + n_tile * (BN // 128)
            a_base = A + group * M * K
            b_base = B + group * N * K
            as_base = AS + group * M * num_k128
            bs0_base = BS + n128_base * num_k128
            if BN == 256:
                bs1_base = BS + (n128_base + 1) * num_k128
            out_base = Out + group * M * N

            num_m_tiles = (count + BM - 1) // BM
            for m_tile in range(num_m_tiles):
                m_start = m_tile * BM
                m_offs = m_start + tl.arange(0, BM)
                acc = tl.zeros((BM, BN), dtype=tl.float32)

                for jb in range(num_k_big):
                    a_big = tl.load(tl.make_block_ptr(
                        a_base, (M, K), (K, 1), (m_start, jb * BK_BIG), (BM, BK_BIG), (1, 0)
                    ))
                    b_big = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n_start, jb * BK_BIG), (BN, BK_BIG), (1, 0)
                    ))
                    for sub in tl.static_range(K_SUBS):
                        j = jb * K_SUBS + sub
                        if K_SUBS > 1:
                            a = ascend_ext.extract_slice(
                                a_big, (0, sub * 128), (BM, 128), (1, 1))
                            b = ascend_ext.extract_slice(
                                b_big, (0, sub * 128), (BN, 128), (1, 1))
                        else:
                            a = a_big
                            b = b_big
                        sa = tl.load(as_base + m_offs * num_k128 + j)
                        sb0 = tl.load(bs0_base + j)
                        if BN == 256:
                            sb1 = tl.load(bs1_base + j)
                            sb = tl.where(half_mask, sb0, sb1)
                            scale = sa[:, None] * sb[None, :]
                        else:
                            scale = (sa * sb0)[:, None]
                        part = tl.dot(a, tl.trans(b))
                        acc = acc + part * scale

                tl.store(
                    tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start, n_start), (BM, BN), (1, 0)),
                    acc.to(tl.bfloat16),
                )


@triton.jit
def _moe_fp8_decode_dual128(
    A, AS, B, BS, Counts, Out,
    E: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, GROUP_INNER: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // 256
    num_n128 = N // 128
    num_k128 = K // 128
    num_k256 = K // 256
    active_E = 0
    for g in range(E):
        if tl.load(Counts + g) > 0:
            active_E += 1
    for task_id in range(pid, active_E * num_n, NUM_CORES):
        if GROUP_INNER:
            n_tile = task_id // active_E
            a_idx = (task_id + n_tile) % active_E
        else:
            a_idx = task_id // num_n
            n_tile = task_id % num_n
        group = 0
        cnt = 0
        for g in range(E):
            cg = tl.load(Counts + g)
            if cg > 0:
                if cnt == a_idx:
                    group = g
                cnt += 1
        count = tl.load(Counts + group)
        if count > M:
            count = M
        if count > 0:
            n0_start = n_tile * 256
            n1_start = n0_start + 128
            n128_base = group * num_n128 + n_tile * 2
            a_base = A + group * M * K
            b_base = B + group * N * K
            as_base = AS + group * M * num_k128
            bs0_base = BS + n128_base * num_k128
            bs1_base = BS + (n128_base + 1) * num_k128
            out_base = Out + group * M * N
            num_m_tiles = (count + BM - 1) // BM
            for m_tile in range(num_m_tiles):
                m_start = m_tile * BM
                m_offs = m_start + tl.arange(0, BM)
                acc0 = tl.zeros((BM, 128), dtype=tl.float32)
                acc1 = tl.zeros((BM, 128), dtype=tl.float32)
                for jb in range(num_k256):
                    a_big = tl.load(tl.make_block_ptr(
                        a_base, (M, K), (K, 1), (m_start, jb * 256), (BM, 256), (1, 0)))
                    b0_big = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n0_start, jb * 256), (128, 256), (1, 0)))
                    b1_big = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n1_start, jb * 256), (128, 256), (1, 0)))
                    for sub in tl.static_range(2):
                        j = jb * 2 + sub
                        a = ascend_ext.extract_slice(a_big, (0, sub * 128), (BM, 128), (1, 1))
                        b0 = ascend_ext.extract_slice(b0_big, (0, sub * 128), (128, 128), (1, 1))
                        b1 = ascend_ext.extract_slice(b1_big, (0, sub * 128), (128, 128), (1, 1))
                        sa = tl.load(as_base + m_offs * num_k128 + j)
                        sb0 = tl.load(bs0_base + j)
                        sb1 = tl.load(bs1_base + j)
                        p0 = tl.dot(a, tl.trans(b0))
                        p1 = tl.dot(a, tl.trans(b1))
                        acc0 = acc0 + p0 * (sa * sb0)[:, None]
                        acc1 = acc1 + p1 * (sa * sb1)[:, None]
                tl.store(tl.make_block_ptr(
                    out_base, (M, N), (N, 1), (m_start, n0_start), (BM, 128), (1, 0)),
                    acc0.to(tl.bfloat16))
                tl.store(tl.make_block_ptr(
                    out_base, (M, N), (N, 1), (m_start, n1_start), (BM, 128), (1, 0)),
                    acc1.to(tl.bfloat16))


@triton.jit
def _moe_fp8_decode_bn512b(
    A, AS, B, BS, Counts, Out,
    E: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BK_BIG: tl.constexpr,
    GROUP_INNER: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // 512
    num_n128 = N // 128
    num_k128 = K // 128
    num_k_big = K // BK_BIG
    K_SUBS: tl.constexpr = BK_BIG // 128
    half_mask = tl.arange(0, 256) < 128
    active_E = 0
    for g in range(E):
        if tl.load(Counts + g) > 0:
            active_E += 1

    for task_id in range(pid, active_E * num_n, NUM_CORES):
        if GROUP_INNER:
            a_idx = task_id % active_E
            n_tile = task_id // active_E
        else:
            a_idx = task_id // num_n
            n_tile = task_id % num_n
        group = 0
        cnt = 0
        for g in range(E):
            cg = tl.load(Counts + g)
            if cg > 0:
                if cnt == a_idx:
                    group = g
                cnt += 1
        count = tl.load(Counts + group)
        if count > M:
            count = M
        if count > 0:
            n_start = n_tile * 512
            n128_base = group * num_n128 + n_tile * 4
            a_base = A + group * M * K
            b_base = B + group * N * K
            as_base = AS + group * M * num_k128
            bs0_base = BS + n128_base * num_k128
            bs1_base = BS + (n128_base + 1) * num_k128
            bs2_base = BS + (n128_base + 2) * num_k128
            bs3_base = BS + (n128_base + 3) * num_k128
            out_base = Out + group * M * N

            num_m_tiles = (count + BM - 1) // BM
            for m_tile in range(num_m_tiles):
                m_start = m_tile * BM
                m_offs = m_start + tl.arange(0, BM)
                acc0 = tl.zeros((BM, 256), dtype=tl.float32)
                acc1 = tl.zeros((BM, 256), dtype=tl.float32)

                for jb in range(num_k_big):
                    a_big = tl.load(tl.make_block_ptr(
                        a_base, (M, K), (K, 1), (m_start, jb * BK_BIG), (BM, BK_BIG), (1, 0)
                    ))
                    b0_big = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n_start, jb * BK_BIG), (256, BK_BIG), (1, 0)
                    ))
                    b1_big = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n_start + 256, jb * BK_BIG), (256, BK_BIG), (1, 0)
                    ))
                    for sub in tl.static_range(K_SUBS):
                        j = jb * K_SUBS + sub
                        if K_SUBS > 1:
                            a = ascend_ext.extract_slice(a_big, (0, sub * 128), (BM, 128), (1, 1))
                            b0 = ascend_ext.extract_slice(b0_big, (0, sub * 128), (256, 128), (1, 1))
                            b1 = ascend_ext.extract_slice(b1_big, (0, sub * 128), (256, 128), (1, 1))
                        else:
                            a = a_big
                            b0 = b0_big
                            b1 = b1_big
                        sa = tl.load(as_base + m_offs * num_k128 + j)
                        s00 = tl.load(bs0_base + j)
                        s01 = tl.load(bs1_base + j)
                        s10 = tl.load(bs2_base + j)
                        s11 = tl.load(bs3_base + j)
                        sba = tl.where(half_mask, s00, s01)
                        sbb = tl.where(half_mask, s10, s11)
                        p0 = tl.dot(a, tl.trans(b0))
                        p1 = tl.dot(a, tl.trans(b1))
                        acc0 = acc0 + p0 * (sa[:, None] * sba[None, :])
                        acc1 = acc1 + p1 * (sa[:, None] * sbb[None, :])

                tl.store(
                    tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start, n_start), (BM, 256), (1, 0)),
                    acc0.to(tl.bfloat16))
                tl.store(
                    tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start, n_start + 256), (BM, 256), (1, 0)),
                    acc1.to(tl.bfloat16))


@triton.jit
def _moe_fp8_decode_bn512k_dynbm(
    A, AS, B, BS, Counts, Out,
    E: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, GROUP_INNER: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // 512
    num_n128 = N // 128
    num_k128 = K // 128
    total_tasks = E * num_n
    half_mask = tl.arange(0, 256) < 128

    for task_id in range(pid, total_tasks, NUM_CORES):
        if GROUP_INNER:
            n_tile = task_id // E
            group = (task_id + n_tile) % E
        else:
            group = task_id // num_n
            n_tile = task_id % num_n
        count = tl.load(Counts + group)
        if count > M:
            count = M
        if count > 0:
            n_start = n_tile * 512
            n128_base = group * num_n128 + n_tile * 4
            a_base = A + group * M * K
            b_base = B + group * N * K
            as_base = AS + group * M * num_k128
            bs0_base = BS + n128_base * num_k128
            bs1_base = BS + (n128_base + 1) * num_k128
            bs2_base = BS + (n128_base + 2) * num_k128
            bs3_base = BS + (n128_base + 3) * num_k128
            out_base = Out + group * M * N


            if count <= 16:
                num_m_tiles_s = (count + 16 - 1) // 16
                for m_tile_s in range(num_m_tiles_s):
                    m_start_s = m_tile_s * 16
                    m_offs_s = m_start_s + tl.arange(0, 16)
                    acc0_s = tl.zeros((16, 256), dtype=tl.float32)
                    acc1_s = tl.zeros((16, 256), dtype=tl.float32)
                    for j in range(num_k128):
                        a_s = tl.load(tl.make_block_ptr(
                            a_base, (M, K), (K, 1), (m_start_s, j * 128), (16, 128), (1, 0)))
                        b0_s = tl.load(tl.make_block_ptr(
                            b_base, (N, K), (K, 1), (n_start, j * 128), (256, 128), (1, 0)))
                        b1_s = tl.load(tl.make_block_ptr(
                            b_base, (N, K), (K, 1), (n_start + 256, j * 128), (256, 128), (1, 0)))
                        sa_s = tl.load(as_base + m_offs_s * num_k128 + j)
                        s00_s = tl.load(bs0_base + j); s01_s = tl.load(bs1_base + j)
                        s10_s = tl.load(bs2_base + j); s11_s = tl.load(bs3_base + j)
                        sba_s = tl.where(half_mask, s00_s, s01_s)
                        sbb_s = tl.where(half_mask, s10_s, s11_s)
                        p0_s = tl.dot(a_s, tl.trans(b0_s))
                        p1_s = tl.dot(a_s, tl.trans(b1_s))
                        acc0_s = acc0_s + p0_s * (sa_s[:, None] * sba_s[None, :])
                        acc1_s = acc1_s + p1_s * (sa_s[:, None] * sbb_s[None, :])
                    tl.store(tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start_s, n_start), (16, 256), (1, 0)),
                        acc0_s.to(tl.bfloat16))
                    tl.store(tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start_s, n_start + 256), (16, 256), (1, 0)),
                        acc1_s.to(tl.bfloat16))
            else:
                num_m_tiles_h = (count + 32 - 1) // 32
                for m_tile_h in range(num_m_tiles_h):
                    m_start_h = m_tile_h * 32
                    m_offs_h = m_start_h + tl.arange(0, 32)
                    acc0_h = tl.zeros((32, 256), dtype=tl.float32)
                    acc1_h = tl.zeros((32, 256), dtype=tl.float32)
                    for j in range(num_k128):
                        a_h = tl.load(tl.make_block_ptr(
                            a_base, (M, K), (K, 1), (m_start_h, j * 128), (32, 128), (1, 0)))
                        b0_h = tl.load(tl.make_block_ptr(
                            b_base, (N, K), (K, 1), (n_start, j * 128), (256, 128), (1, 0)))
                        b1_h = tl.load(tl.make_block_ptr(
                            b_base, (N, K), (K, 1), (n_start + 256, j * 128), (256, 128), (1, 0)))
                        sa_h = tl.load(as_base + m_offs_h * num_k128 + j)
                        s00_h = tl.load(bs0_base + j); s01_h = tl.load(bs1_base + j)
                        s10_h = tl.load(bs2_base + j); s11_h = tl.load(bs3_base + j)
                        sba_h = tl.where(half_mask, s00_h, s01_h)
                        sbb_h = tl.where(half_mask, s10_h, s11_h)
                        p0_h = tl.dot(a_h, tl.trans(b0_h))
                        p1_h = tl.dot(a_h, tl.trans(b1_h))
                        acc0_h = acc0_h + p0_h * (sa_h[:, None] * sba_h[None, :])
                        acc1_h = acc1_h + p1_h * (sa_h[:, None] * sbb_h[None, :])
                    tl.store(tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start_h, n_start), (32, 256), (1, 0)),
                        acc0_h.to(tl.bfloat16))
                    tl.store(tl.make_block_ptr(
                        out_base, (M, N), (N, 1), (m_start_h, n_start + 256), (32, 256), (1, 0)),
                        acc1_h.to(tl.bfloat16))

@triton.jit
def _moe_fp8_e8_adaptive(
    A, AS, B, BS, Counts, Out,
    E: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUP_INNER: tl.constexpr, SCHED: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n256 = N // 256
    num_n128 = N // 128
    num_k128 = K // 128
    total_tasks = E * num_n256
    half_mask = tl.arange(0, 256) < 128
    for task_id in range(pid, total_tasks, NUM_CORES):
        if SCHED == 1:
            p = task_id % NUM_CORES
            k = task_id // NUM_CORES
            if task_id < 112:
                if p < 16:
                    h = p + 16 * k
                    group = 1 + 2 * (h // 16)
                    n_pair = h % 16
                else:
                    h = (p - 16) + 12 * k
                    group = 2 * (h // 16)
                    n_pair = h % 16
            else:
                group = 6
                n_pair = p
        elif SCHED == 2:
            group = task_id // num_n256
            n_pair = task_id % num_n256
        else:
            if GROUP_INNER:
                n_pair = task_id // E
                group = (task_id + n_pair) % E
            else:
                group = task_id // num_n256
                n_pair = task_id % num_n256
        count = tl.load(Counts + group)
        if count > M:
            count = M
        if count > 0:
            n0_start = n_pair * 256
            n128_base = group * num_n128 + n_pair * 2
            a_base = A + group * M * K
            b_base = B + group * N * K
            as_base = AS + group * num_k128 * M
            bs0_base = BS + n128_base * num_k128
            bs1_base = BS + (n128_base + 1) * num_k128
            out_base = Out + group * M * N
            if count <= 64:
                m_offs_l = tl.arange(0, 64)
                acc_l = tl.zeros((64, 256), dtype=tl.float32)
                for j in range(num_k128):
                    a_big_l = tl.load(tl.make_block_ptr(
                        a_base, (M, K), (K, 1), (0, j * 128), (64, 128), (1, 0)))
                    b_big_l = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n0_start, j * 128), (256, 128), (1, 0)))
                    sa_l = tl.load(as_base + j * M + m_offs_l)
                    sb0_l = tl.load(bs0_base + j)
                    sb1_l = tl.load(bs1_base + j)
                    sb_l = tl.where(half_mask, sb0_l, sb1_l)
                    part_l = tl.dot(a_big_l, tl.trans(b_big_l))
                    acc_l = acc_l + part_l * (sa_l[:, None] * sb_l[None, :])
                tl.store(tl.make_block_ptr(
                    out_base, (M, N), (N, 1), (0, n0_start), (64, 256), (1, 0)),
                    acc_l.to(tl.bfloat16))
            else:
                m_offs_h = tl.arange(0, 128)
                acc_h = tl.zeros((128, 256), dtype=tl.float32)
                for j in range(num_k128):
                    a_big_h = tl.load(tl.make_block_ptr(
                        a_base, (M, K), (K, 1), (0, j * 128), (128, 128), (1, 0)))
                    b_big_h = tl.load(tl.make_block_ptr(
                        b_base, (N, K), (K, 1), (n0_start, j * 128), (256, 128), (1, 0)))
                    sa_h = tl.load(as_base + j * M + m_offs_h)
                    sb0_h = tl.load(bs0_base + j)
                    sb1_h = tl.load(bs1_base + j)
                    sb_h = tl.where(half_mask, sb0_h, sb1_h)
                    part_h = tl.dot(a_big_h, tl.trans(b_big_h))
                    acc_h = acc_h + part_h * (sa_h[:, None] * sb_h[None, :])
                tl.store(tl.make_block_ptr(
                    out_base, (M, N), (N, 1), (0, n0_start), (128, 256), (1, 0)),
                    acc_h.to(tl.bfloat16))


def moe_grouped_gemm_fp8(a, a_scale, b, b_scale, layout_metadata, out=None):
    groups, m, k = a.shape
    n = b.shape[1]
    if a.dtype != torch.float8_e4m3fn or b.dtype != a.dtype:
        raise ValueError("expected float8_e4m3fn")
    if k % 128 or n % 128 or a_scale.shape != (groups, m, k // 128) or \
            b_scale.shape != (groups, n // 128, k // 128):
        raise ValueError("invalid block scale layout")
    if out is None:
        out = torch.empty((groups, m, n), dtype=torch.bfloat16, device=a.device)
    if out.shape != (groups, m, n) or out.dtype != torch.bfloat16 or \
            out.device != a.device or not out.is_contiguous():
        raise ValueError("invalid out")
    for name, src in zip(("a", "a_scale", "b", "b_scale", "layout_metadata"),
                         (a, a_scale, b, b_scale, layout_metadata)):
        if min(src.data_ptr() + src.nbytes, out.data_ptr() + out.nbytes) > max(
                src.data_ptr(), out.data_ptr()):
            raise ValueError(f"out must not overlap {name}")
    if m:
        ac = a if a.is_contiguous() else a.contiguous()
        asc = a_scale if a_scale.is_contiguous() else a_scale.contiguous()
        bc = b if b.is_contiguous() else b.contiguous()
        bsc = b_scale if b_scale.is_contiguous() else b_scale.contiguous()
        mc = layout_metadata if layout_metadata.is_contiguous() else layout_metadata.contiguous()
        if m == 256:
            group_inner = (groups == 16 and k > 2048) or (groups == 32 and k <= 2048)
        else:
            group_inner = (k <= 2048)
        if groups <= 8 and m == 128 and n % 256 == 0 and k % 128 == 0:
            nk = k // 128
            ast = torch.empty((groups, nk, m), dtype=torch.float32, device=a.device)
            block_m = min(32, triton.next_power_of_2(m))
            block_k = triton.next_power_of_2(nk)
            _transpose_scale[(groups * triton.cdiv(m, block_m),)](
                asc, ast, groups, m, nk, block_m, block_k)
            sched = 0
            if groups == 8 and n // 256 == 16:
                sched = 1
            elif groups == 8 and n // 256 == 28:
                sched = 2
            _moe_fp8_e8_adaptive[(28,)](
                ac, ast, bc, bsc, mc, out, groups, m, n, k,
                group_inner, sched, 28, multibuffer=True)
        else:
            if m == 64:
                bm = 8 if groups == 16 else 4
            elif m == 256 and groups == 48:
                bm = 8
            elif groups == 16 and m >= 256:
                bm = 32
            else:
                bm = 16
            if m % bm != 0 and m % 16 == 0:
                bm = 16
            bn = 256 if (n % 256 == 0) else 128
            bk = 128 if (k == 1536 and m == 256) else (256 if (k % 256 == 0) else 128)
            if m == 64 and groups == 48 and k == 7168 and n % 256 == 0 and m % bm == 0:
                _moe_fp8_decode_dual128[(28,)](
                    ac, asc, bc, bsc, mc, out, groups, m, n, k,
                    bm, group_inner, 28, multibuffer=False)
            elif bm <= 16 and m % bm == 0 and n % 512 == 0 and k % 256 == 0:
                _moe_fp8_decode_bn512b[(28,)](
                    ac, asc, bc, bsc, mc, out, groups, m, n, k,
                    bm, 256, group_inner, 28, multibuffer=False)
            elif m % bm == 0 and n % 512 == 0 and k == 1536 and m == 256:
                _moe_fp8_decode_bn512k_dynbm[(28,)](
                    ac, asc, bc, bsc, mc, out, groups, m, n, k,
                    bm, group_inner, 28, multibuffer=True)
            elif m % bm == 0 and n % 256 == 0 and k % 256 == 0:
                _moe_fp8_decode_dual128[(28,)](
                    ac, asc, bc, bsc, mc, out, groups, m, n, k,
                    bm, group_inner, 28, multibuffer=False)
            elif m % bm == 0 and n % bn == 0 and k % bk == 0:
                _moe_fp8_decode_bk[(28,)](
                    ac, asc, bc, bsc, mc, out, groups, m, n, k,
                    bm, bn, bk, group_inner, 28, multibuffer=True)
            else:
                _expert[(groups * triton.cdiv(m, 32) * (n // 32),)](
                    _unpack_fp8(ac), asc, _unpack_fp8(bc), bsc, mc, out, m, n, k)
    return out


# Submission adapter alias: runner imports fp8.moe
moe = moe_grouped_gemm_fp8

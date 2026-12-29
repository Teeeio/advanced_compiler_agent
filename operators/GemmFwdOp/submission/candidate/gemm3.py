"""OpenTileIR/Triton GemmFwdOp with explicit unmasked rectangular DMA fast path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_unmasked_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    TRANS_A: tl.constexpr, TRANS_B: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_in_group = GROUP_M * num_n
    group_id = pid // num_in_group
    first_m = group_id * GROUP_M
    group_size = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_in_group) % group_size
    pid_n = (pid % num_in_group) // group_size
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for kk in tl.range(0, K // BK):
        kv = kk * BK + rk
        if TRANS_A:
            a = tl.load(a_ptr + kv[None, :] * M + rm[:, None])
        else:
            a = tl.load(a_ptr + rm[:, None] * K + kv[None, :])
        if TRANS_B:
            b = tl.load(b_ptr + rn[None, :] * K + kv[:, None])
        else:
            b = tl.load(b_ptr + kv[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _gemm_masked_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    TRANS_A: tl.constexpr, TRANS_B: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_in_group = GROUP_M * num_n
    group_id = pid // num_in_group
    first_m = group_id * GROUP_M
    group_size = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_in_group) % group_size
    pid_n = (pid % num_in_group) // group_size
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BM, BN), tl.float32)
    for kk in tl.range(0, tl.cdiv(K, BK)):
        kv = kk * BK + rk
        km = kv < K
        if TRANS_A:
            a = tl.load(a_ptr + kv[None, :] * M + rm[:, None],
                        mask=mm[:, None] & km[None, :], other=0.0)
        else:
            a = tl.load(a_ptr + rm[:, None] * K + kv[None, :],
                        mask=mm[:, None] & km[None, :], other=0.0)
        if TRANS_B:
            b = tl.load(b_ptr + rn[None, :] * K + kv[:, None],
                        mask=nm[None, :] & km[:, None], other=0.0)
        else:
            b = tl.load(b_ptr + kv[:, None] * N + rn[None, :],
                        mask=km[:, None] & nm[None, :], other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mm[:, None] & nm[None, :])


def _tiles(M, N, K):
    if M <= 16:
        bm = 16
    elif M <= 32:
        bm = 32
    elif M <= 64:
        bm = 64
    else:
        bm = 128
    bn = 128 if N >= 128 else 64
    bk = 64
    return bm, bn, bk


def gemm(a, b, trans_a=False, trans_b=True, bm=None, bn=None, bk=None, group_m=8):
    a = a.contiguous(); b = b.contiguous()
    M, K = (a.shape[1], a.shape[0]) if trans_a else a.shape
    N = b.shape[0] if trans_b else b.shape[1]
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    dbm, dbn, dbk = _tiles(M, N, K)
    bm = bm or dbm; bn = bn or dbn; bk = bk or dbk
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    if M % bm == 0 and N % bn == 0 and K % bk == 0 and not trans_a:
        _gemm_unmasked_kernel[grid](a, b, out, M, N, K, trans_a, trans_b, bm, bn, bk, group_m, num_warps=4)
    else:
        _gemm_masked_kernel[grid](a, b, out, M, N, K, trans_a, trans_b, bm, bn, bk, group_m, num_warps=4)
    return out

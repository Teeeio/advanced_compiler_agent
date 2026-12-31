"""OpenTileIR/Triton MHCPreFwdOp: MHCPre projection + Sinkhorn residual mixing."""
import argparse
import math
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _mhc_pre_kernel(
    phi_ptr,
    x_ptr,
    b_ptr,
    x_res_ptr,
    x_layer_ptr,
    h_post_ptr,
    X_DIM: tl.constexpr,
    C_X: tl.constexpr,
    N_EXPAND: tl.constexpr,
    PHI_COLS: tl.constexpr,
    ALPHA_PRE: tl.constexpr,
    ALPHA_POST: tl.constexpr,
    ALPHA_RES: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
    SINKHORN_EPS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
):
    b = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_h = tl.arange(0, H_PAD)
    mask_h = offs_h < PHI_COLS
    acc_h = tl.zeros([H_PAD], dtype=tl.float32)
    sumsq = tl.zeros([], dtype=tl.float32)
    n_k = tl.cdiv(X_DIM, BLOCK_K)
    x_base = b * X_DIM
    for kb in range(0, n_k):
        k = kb * BLOCK_K + offs_k
        mask_k = k < X_DIM
        xv = tl.load(x_ptr + x_base + k, mask=mask_k, other=0.0).to(tl.float32)
        phi = tl.load(
            phi_ptr + k[:, None] * PHI_COLS + offs_h[None, :],
            mask=mask_k[:, None] & mask_h[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_h += tl.sum(xv[:, None] * phi, axis=0)
        sumsq += tl.sum(xv * xv, axis=0)

    r = tl.sqrt(sumsq) / (X_DIM ** 0.5) + 0.0001
    inv_r = 1.0 / r
    offs_n = tl.arange(0, N_PAD)
    mask_n = offs_n < N_EXPAND

    # Gather pre/post/res slices from the projected h vector.
    pre_vals = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    post_vals = tl.load(
        b_ptr + N_EXPAND + offs_n, mask=mask_n, other=0.0
    ).to(tl.float32)
    h_pre = tl.where(mask_n, acc_h_at(acc_h, offs_n, offs_h), 0.0)
    h_post_v = tl.where(
        mask_n, acc_h_at(acc_h, N_EXPAND + offs_n, offs_h), 0.0
    )
    h_pre = 1.0 / (1.0 + tl.exp(-(ALPHA_PRE * h_pre * inv_r + pre_vals)))
    h_post = 2.0 / (1.0 + tl.exp(-(ALPHA_POST * h_post_v * inv_r + post_vals)))
    tl.store(h_post_ptr + b * N_EXPAND + offs_n, h_post, mask=mask_n)

    res_off = 2 * N_EXPAND
    res_pos = tl.arange(0, N_PAD * N_PAD)
    res_mask = res_pos < N_EXPAND * N_EXPAND
    res_idx = res_off + res_pos
    res_vals = tl.where(
        res_mask, acc_h_at(acc_h, res_idx, offs_h), 0.0
    )
    res_b = tl.load(b_ptr + res_idx, mask=res_mask, other=0.0).to(tl.float32)
    h_res_flat = ALPHA_RES * res_vals * inv_r + res_b
    h_res = tl.reshape(h_res_flat, (N_PAD, N_PAD))
    # Mask padded rows/cols to 0 before Sinkhorn.
    valid2 = (offs_n[:, None] < N_EXPAND) & (offs_n[None, :] < N_EXPAND)
    h_res = tl.where(valid2, h_res, 0.0)
    row_max = tl.max(h_res, axis=1)
    h_res = tl.exp(h_res - row_max[:, None])
    h_res = tl.where(valid2, h_res, 0.0)
    for _ in range(SINKHORN_REPEAT):
        row_sum = tl.sum(h_res, axis=1)
        h_res = h_res / (row_sum[:, None] + SINKHORN_EPS)
        col_sum = tl.sum(h_res, axis=0)
        h_res = h_res / (col_sum[None, :] + SINKHORN_EPS)
        h_res = tl.where(valid2, h_res, 0.0)

    hp0 = tl.sum(tl.where(offs_n == 0, h_pre, 0.0), axis=0)
    hp1 = tl.sum(tl.where(offs_n == 1, h_pre, 0.0), axis=0)
    hp2 = tl.sum(tl.where(offs_n == 2, h_pre, 0.0), axis=0)
    hp3 = tl.sum(tl.where(offs_n == 3, h_pre, 0.0), axis=0)
    r00 = _mat_at(h_res, offs_n, 0, 0)
    r01 = _mat_at(h_res, offs_n, 0, 1)
    r02 = _mat_at(h_res, offs_n, 0, 2)
    r03 = _mat_at(h_res, offs_n, 0, 3)
    r10 = _mat_at(h_res, offs_n, 1, 0)
    r11 = _mat_at(h_res, offs_n, 1, 1)
    r12 = _mat_at(h_res, offs_n, 1, 2)
    r13 = _mat_at(h_res, offs_n, 1, 3)
    r20 = _mat_at(h_res, offs_n, 2, 0)
    r21 = _mat_at(h_res, offs_n, 2, 1)
    r22 = _mat_at(h_res, offs_n, 2, 2)
    r23 = _mat_at(h_res, offs_n, 2, 3)
    r30 = _mat_at(h_res, offs_n, 3, 0)
    r31 = _mat_at(h_res, offs_n, 3, 1)
    r32 = _mat_at(h_res, offs_n, 3, 2)
    r33 = _mat_at(h_res, offs_n, 3, 3)
    offs_c = tl.arange(0, BLOCK_C)
    n_c = tl.cdiv(C_X, BLOCK_C)
    for cb in range(0, n_c):
        c = cb * BLOCK_C + offs_c
        mask_c = c < C_X
        x0 = tl.load(x_ptr + x_base + 0 * C_X + c, mask=mask_c, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + 1 * C_X + c, mask=mask_c, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + 2 * C_X + c, mask=mask_c, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + 3 * C_X + c, mask=mask_c, other=0.0).to(tl.float32)
        layer = hp0 * x0 + hp1 * x1 + hp2 * x2 + hp3 * x3
        tl.store(
            x_layer_ptr + b * C_X + c,
            layer.to(x_layer_ptr.dtype.element_ty),
            mask=mask_c,
        )
        o0 = r00 * x0 + r01 * x1 + r02 * x2 + r03 * x3
        o1 = r10 * x0 + r11 * x1 + r12 * x2 + r13 * x3
        o2 = r20 * x0 + r21 * x1 + r22 * x2 + r23 * x3
        o3 = r30 * x0 + r31 * x1 + r32 * x2 + r33 * x3
        tl.store(x_res_ptr + x_base + 0 * C_X + c, o0.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 1 * C_X + c, o1.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 2 * C_X + c, o2.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 3 * C_X + c, o3.to(x_res_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def acc_h_at(acc_h, idx, offs_h):
    """Gather entries of a 1-D accumulator using a masked reduction."""
    idx = tl.where(idx >= 0, idx, 0)
    return tl.sum(tl.where(offs_h[:, None] == idx[None, :], acc_h[:, None], 0.0), axis=0)


@triton.jit
def _mat_at(mat, offs_n, i, k):
    return tl.sum(
        tl.sum(
            tl.where((offs_n[:, None] == i) & (offs_n[None, :] == k), mat, 0.0),
            axis=1,
        ),
        axis=0,
    )


@triton.jit
def _mhc_pre_proj_kernel(
    phi_ptr,
    x_ptr,
    partial_ptr,
    X_DIM: tl.constexpr,
    PHI_COLS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    H_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_h = tl.arange(0, H_PAD)
    mask_k = offs_k < X_DIM
    mask_h = offs_h < PHI_COLS
    xv = tl.load(x_ptr + b * X_DIM + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    phi = tl.load(
        phi_ptr + offs_k[:, None] * PHI_COLS + offs_h[None, :],
        mask=mask_k[:, None] & mask_h[None, :],
        other=0.0,
    ).to(tl.float32)
    acc_h = tl.sum(xv[:, None] * phi, axis=0)
    sumsq = tl.sum(xv * xv, axis=0)
    row = (b * SPLITS + kb) * (H_PAD + 1)
    tl.store(partial_ptr + row + offs_h, acc_h)
    tl.store(partial_ptr + row + H_PAD, sumsq)


@triton.jit
def _mhc_pre_mix_kernel(
    partial_ptr,
    x_ptr,
    b_ptr,
    x_res_ptr,
    x_layer_ptr,
    h_post_ptr,
    X_DIM: tl.constexpr,
    C_X: tl.constexpr,
    N_EXPAND: tl.constexpr,
    PHI_COLS: tl.constexpr,
    ALPHA_PRE: tl.constexpr,
    ALPHA_POST: tl.constexpr,
    ALPHA_RES: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
    SINKHORN_EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    N_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    GROUP_C: tl.constexpr,
):
    b = tl.program_id(0)
    cg = tl.program_id(1)
    offs_h = tl.arange(0, H_PAD)
    acc_h = tl.zeros([H_PAD], dtype=tl.float32)
    sumsq = tl.zeros([], dtype=tl.float32)
    for s in range(SPLITS):
        row = (b * SPLITS + s) * (H_PAD + 1)
        acc_h += tl.load(partial_ptr + row + offs_h)
        sumsq += tl.load(partial_ptr + row + H_PAD)
    r = tl.sqrt(sumsq) / (X_DIM ** 0.5) + 0.0001
    inv_r = 1.0 / r
    offs_n = tl.arange(0, N_PAD)
    mask_n = offs_n < N_EXPAND

    pre_vals = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    post_vals = tl.load(b_ptr + N_EXPAND + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    h_pre = tl.where(mask_n, tl.sum(tl.where(offs_h[:, None] == offs_n[None, :], acc_h[:, None], 0.0), axis=0), 0.0)
    h_post_v = tl.where(mask_n, tl.sum(tl.where(offs_h[:, None] == (N_EXPAND + offs_n)[None, :], acc_h[:, None], 0.0), axis=0), 0.0)
    h_pre = 1.0 / (1.0 + tl.exp(-(ALPHA_PRE * h_pre * inv_r + pre_vals)))
    h_post = 2.0 / (1.0 + tl.exp(-(ALPHA_POST * h_post_v * inv_r + post_vals)))

    res_off = 2 * N_EXPAND
    res_pos = tl.arange(0, N_PAD * N_PAD)
    res_mask = res_pos < N_EXPAND * N_EXPAND
    res_idx = res_off + res_pos
    res_vals = tl.where(res_mask, tl.sum(tl.where(offs_h[:, None] == res_idx[None, :], acc_h[:, None], 0.0), axis=0), 0.0)
    res_b = tl.load(b_ptr + res_idx, mask=res_mask, other=0.0).to(tl.float32)
    h_res_flat = ALPHA_RES * res_vals * inv_r + res_b
    h_res = tl.reshape(h_res_flat, (N_PAD, N_PAD))
    valid2 = (offs_n[:, None] < N_EXPAND) & (offs_n[None, :] < N_EXPAND)
    h_res = tl.where(valid2, h_res, 0.0)
    row_max = tl.max(h_res, axis=1)
    h_res = tl.exp(h_res - row_max[:, None])
    h_res = tl.where(valid2, h_res, 0.0)
    for _ in range(SINKHORN_REPEAT):
        row_sum = tl.sum(h_res, axis=1)
        h_res = h_res / (row_sum[:, None] + SINKHORN_EPS)
        col_sum = tl.sum(h_res, axis=0)
        h_res = h_res / (col_sum[None, :] + SINKHORN_EPS)
        h_res = tl.where(valid2, h_res, 0.0)

    tl.store(h_post_ptr + b * N_EXPAND + offs_n, h_post, mask=mask_n)
    hp0 = tl.sum(tl.where(offs_n == 0, h_pre, 0.0), axis=0)
    hp1 = tl.sum(tl.where(offs_n == 1, h_pre, 0.0), axis=0)
    hp2 = tl.sum(tl.where(offs_n == 2, h_pre, 0.0), axis=0)
    hp3 = tl.sum(tl.where(offs_n == 3, h_pre, 0.0), axis=0)
    r00 = _mat_at(h_res, offs_n, 0, 0)
    r01 = _mat_at(h_res, offs_n, 0, 1)
    r02 = _mat_at(h_res, offs_n, 0, 2)
    r03 = _mat_at(h_res, offs_n, 0, 3)
    r10 = _mat_at(h_res, offs_n, 1, 0)
    r11 = _mat_at(h_res, offs_n, 1, 1)
    r12 = _mat_at(h_res, offs_n, 1, 2)
    r13 = _mat_at(h_res, offs_n, 1, 3)
    r20 = _mat_at(h_res, offs_n, 2, 0)
    r21 = _mat_at(h_res, offs_n, 2, 1)
    r22 = _mat_at(h_res, offs_n, 2, 2)
    r23 = _mat_at(h_res, offs_n, 2, 3)
    r30 = _mat_at(h_res, offs_n, 3, 0)
    r31 = _mat_at(h_res, offs_n, 3, 1)
    r32 = _mat_at(h_res, offs_n, 3, 2)
    r33 = _mat_at(h_res, offs_n, 3, 3)
    x_base = b * X_DIM
    offs_c0 = tl.arange(0, BLOCK_C)
    for ci in range(GROUP_C):
        cb = cg * GROUP_C + ci
        offs_c = cb * BLOCK_C + offs_c0
        mask_c = (offs_c < C_X) & (cb < tl.cdiv(C_X, BLOCK_C))
        x0 = tl.load(x_ptr + x_base + 0 * C_X + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + 1 * C_X + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + 2 * C_X + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + 3 * C_X + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        layer = hp0 * x0 + hp1 * x1 + hp2 * x2 + hp3 * x3
        tl.store(x_layer_ptr + b * C_X + offs_c, layer.to(x_layer_ptr.dtype.element_ty), mask=mask_c)
        o0 = r00 * x0 + r01 * x1 + r02 * x2 + r03 * x3
        o1 = r10 * x0 + r11 * x1 + r12 * x2 + r13 * x3
        o2 = r20 * x0 + r21 * x1 + r22 * x2 + r23 * x3
        o3 = r30 * x0 + r31 * x1 + r32 * x2 + r33 * x3
        tl.store(x_res_ptr + x_base + 0 * C_X + offs_c, o0.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 1 * C_X + offs_c, o1.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 2 * C_X + offs_c, o2.to(x_res_ptr.dtype.element_ty), mask=mask_c)
        tl.store(x_res_ptr + x_base + 3 * C_X + offs_c, o3.to(x_res_ptr.dtype.element_ty), mask=mask_c)


def mhc_pre(
    phi,
    x,
    b,
    alpha_pre=1.0,
    alpha_post=1.0,
    alpha_res=1.0,
    sinkhorn_repeat=20,
    sinkhorn_eps=0.02,
    BLOCK_K=256,
    BLOCK_C=256,
):
    phi = phi.contiguous()
    x = x.contiguous()
    b = b.contiguous()
    B, X_DIM = x.shape
    PHI_COLS = phi.shape[1]
    n_expand = int(round(math.sqrt(PHI_COLS + 1) - 1))
    if n_expand * n_expand + 2 * n_expand != PHI_COLS or X_DIM % n_expand != 0 or n_expand != 4:
        raise ValueError("unsupported phi/x shape")
    C_X = X_DIM // n_expand
    x_res = torch.empty_like(x)
    x_layer = torch.empty((B, C_X), dtype=x.dtype, device=x.device)
    h_post = torch.empty((B, n_expand), dtype=torch.float32, device=x.device)
    if B == 0:
        return x_res, x_layer, h_post
    n_pad = triton.next_power_of_2(n_expand)
    h_pad = triton.next_power_of_2(PHI_COLS)
    if B == 1:
        _mhc_pre_kernel[(B,)](
            phi, x, b, x_res, x_layer, h_post,
            X_DIM=X_DIM, C_X=C_X, N_EXPAND=n_expand, PHI_COLS=PHI_COLS,
            ALPHA_PRE=float(alpha_pre), ALPHA_POST=float(alpha_post), ALPHA_RES=float(alpha_res),
            SINKHORN_REPEAT=int(sinkhorn_repeat), SINKHORN_EPS=float(sinkhorn_eps),
            BLOCK_K=1024, BLOCK_C=512, N_PAD=n_pad, H_PAD=h_pad,
            num_warps=4,
        )
        return x_res, x_layer, h_post
    proj_k = 1024
    splits = triton.cdiv(X_DIM, proj_k)
    partial = torch.empty((B, splits, h_pad + 1), dtype=torch.float32, device=x.device)
    _mhc_pre_proj_kernel[(B, splits)](
        phi, x, partial,
        X_DIM=X_DIM, PHI_COLS=PHI_COLS,
        BLOCK_K=proj_k, H_PAD=h_pad, SPLITS=splits,
        num_warps=4,
    )
    group_c = 2
    n_cblocks = triton.cdiv(C_X, BLOCK_C)
    _mhc_pre_mix_kernel[(B, triton.cdiv(n_cblocks, group_c))](
        partial, x, b, x_res, x_layer, h_post,
        X_DIM=X_DIM, C_X=C_X, N_EXPAND=n_expand, PHI_COLS=PHI_COLS,
        ALPHA_PRE=float(alpha_pre), ALPHA_POST=float(alpha_post), ALPHA_RES=float(alpha_res),
        SINKHORN_REPEAT=int(sinkhorn_repeat), SINKHORN_EPS=float(sinkhorn_eps),
        BLOCK_C=BLOCK_C, N_PAD=n_pad, H_PAD=h_pad, SPLITS=splits, GROUP_C=group_c,
        num_warps=4,
    )
    return x_res, x_layer, h_post


def golden_mhc_pre(
    phi,
    x,
    b,
    alpha_pre=1.0,
    alpha_post=1.0,
    alpha_res=1.0,
    sinkhorn_repeat=20,
    sinkhorn_eps=0.02,
):
    """Independent CPU PyTorch reference for MHCPreFwdOp."""
    phi = torch.as_tensor(phi.detach().cpu(), dtype=torch.float32)
    x = torch.as_tensor(x.detach().cpu(), dtype=torch.float32)
    b = torch.as_tensor(b.detach().cpu(), dtype=torch.float32)
    B, X_DIM = x.shape
    n_expand = int(round(math.sqrt(phi.shape[1] + 1) - 1))
    c_x = X_DIM // n_expand
    H = x @ phi
    r = torch.sqrt((x * x).sum(dim=1)) / math.sqrt(X_DIM) + 0.0001
    h_pre = torch.sigmoid(alpha_pre * H[:, :n_expand] / r[:, None] + b[:n_expand])
    h_post = 2 * torch.sigmoid(
        alpha_post * H[:, n_expand : 2 * n_expand] / r[:, None] + b[n_expand : 2 * n_expand]
    )
    h_res = (
        alpha_res * H[:, 2 * n_expand :] / r[:, None]
        + b[2 * n_expand :]
    ).reshape(B, n_expand, n_expand)
    h_res = torch.exp(h_res - h_res.max(dim=-1, keepdim=True).values)
    for _ in range(sinkhorn_repeat):
        h_res = h_res / (h_res.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        h_res = h_res / (h_res.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    xr = x.reshape(B, n_expand, c_x)
    x_layer = (h_pre.unsqueeze(-1) * xr).sum(dim=1).to(torch.bfloat16)
    x_res = (h_res @ xr).reshape(B, X_DIM).to(torch.bfloat16)
    return x_res, x_layer, h_post


def _check(B, n_expand, c_x, dtype=torch.bfloat16, seed=0, sinkhorn_repeat=1):
    dev = torch.device("npu")
    torch.manual_seed(seed)
    phi = torch.randn(n_expand * c_x, n_expand * n_expand + 2 * n_expand, dtype=torch.float32).npu()
    x = torch.randn(B, n_expand * c_x, dtype=torch.float32).to(dtype).npu()
    b = torch.randn(n_expand * n_expand + 2 * n_expand, dtype=torch.float32).npu()
    kw = dict(alpha_pre=1.0, alpha_post=1.0, alpha_res=1.0,
              sinkhorn_repeat=sinkhorn_repeat, sinkhorn_eps=0.02)
    xr, xl, hp = mhc_pre(phi, x, b, **kw)
    rr, rl, rh = golden_mhc_pre(phi, x, b, **kw)
    torch.testing.assert_close(xr.cpu().float(), rr.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(xl.cpu().float(), rl.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(hp.cpu().float(), rh.float(), atol=1e-2, rtol=1e-2)


def run_L0():
    _check(1, 4, 1280, seed=1)
    _check(2, 4, 1920, seed=2)
    _check(4, 4, 2560, seed=3)


def run_L1():
    _check(1, 4, 257, seed=4, sinkhorn_repeat=2)
    _check(2, 4, 513, seed=5, sinkhorn_repeat=1)


def run_L2():
    for _ in range(2):
        _check(4, 4, 2560, seed=6)


def run_boundary():
    _check(1, 4, 1, seed=7, sinkhorn_repeat=1)
    _check(1, 4, 255, seed=8, sinkhorn_repeat=1)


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

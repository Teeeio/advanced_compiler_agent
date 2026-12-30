"""OpenTileIR/Triton DeltaNetChunkBwdOp (recompute forward + manual backward)."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _dn_prepare(
    k_ptr, v_ptr, beta_ptr, ainv_ptr, w_ptr, u_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colC = rowC
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    k_base = chunk * C * DK
    v_base = chunk * C * DV
    b_base = chunk * C
    Ktile = tl.load(k_ptr + k_base + rowC[:, None] * DK + colK[None, :]).to(tl.float32)
    Ainv = tl.zeros([C, C], dtype=tl.float32)
    wmat = tl.zeros([C, DK], dtype=tl.float32)
    umat = tl.zeros([C, DV], dtype=tl.float32)
    for i in tl.range(0, C):
        k_i = tl.load(k_ptr + k_base + i * DK + colK).to(tl.float32)
        v_i = tl.load(v_ptr + v_base + i * DV + colV).to(tl.float32)
        b_i = tl.load(beta_ptr + b_base + i).to(tl.float32)
        dots = tl.sum(Ktile * k_i[None, :], axis=1)
        mrow = tl.where(rowC < i, b_i * dots, 0.0)
        row_a = -tl.sum(mrow[:, None] * Ainv, axis=0) + (colC == i).to(tl.float32)
        row_w = k_i * b_i - tl.sum(mrow[:, None] * wmat, axis=0)
        row_u = v_i * b_i - tl.sum(mrow[:, None] * umat, axis=0)
        is_i = rowC == i
        Ainv = tl.where(is_i[:, None], row_a[None, :], Ainv)
        wmat = tl.where(is_i[:, None], row_w[None, :], wmat)
        umat = tl.where(is_i[:, None], row_u[None, :], umat)
    tl.store(ainv_ptr + chunk * C * C + rowC[:, None] * C + colC[None, :], Ainv)
    tl.store(w_ptr + k_base + rowC[:, None] * DK + colK[None, :], wmat)
    tl.store(u_ptr + v_base + rowC[:, None] * DV + colV[None, :], umat)


@triton.jit
def _dn_fwd_state(
    k_ptr, w_ptr, u_ptr, S_ptr, vnew_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    bh = tl.program_id(0)
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    h = tl.zeros([DK, DV], dtype=tl.float32)
    for c in tl.range(0, NC):
        chunk = bh * NC + c
        w_base = chunk * C * DK
        v_base = chunk * C * DV
        tl.store(S_ptr + chunk * DK * DV + colK[:, None] * DV + colV[None, :], h)
        acc_wh = tl.zeros([C, DV], dtype=tl.float32)
        for j in tl.range(0, DK):
            wcol = tl.load(w_ptr + w_base + rowC * DK + j)
            hrow = tl.load(S_ptr + chunk * DK * DV + j * DV + colV)
            acc_wh += wcol[:, None] * hrow[None, :]
        utile = tl.load(u_ptr + v_base + rowC[:, None] * DV + colV[None, :])
        vnew = utile - acc_wh
        tl.store(vnew_ptr + v_base + rowC[:, None] * DV + colV[None, :], vnew)
        h_next = h
        for i in tl.range(0, C):
            krow = tl.load(k_ptr + chunk * C * DK + i * DK + colK).to(tl.float32)
            vrow = tl.load(vnew_ptr + v_base + i * DV + colV)
            h_next += krow[:, None] * vrow[None, :]
        h = h_next


@triton.jit
def _dn_attn_ops(
    do_ptr, q_ptr, k_ptr, vnew_ptr, dattn_ptr, dv0_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colC = rowC
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    q_base = chunk * C * DK
    do_base = chunk * C * DV
    lower = rowC[:, None] >= colC[None, :]

    attn = tl.zeros([C, C], dtype=tl.float32)
    for d in tl.range(0, DK):
        qcol = tl.load(q_ptr + q_base + rowC * DK + d).to(tl.float32)
        kcol = tl.load(k_ptr + q_base + rowC * DK + d).to(tl.float32)
        attn += qcol[:, None] * kcol[None, :]
    attn = tl.where(lower, attn, 0.0)

    dv0 = tl.zeros([C, DV], dtype=tl.float32)
    for i in tl.range(0, C):
        arow = tl.sum(tl.where(rowC[:, None] == i, attn, 0.0), axis=0)
        dorow = tl.load(do_ptr + do_base + i * DV + colV).to(tl.float32)
        dv0 += arow[:, None] * dorow[None, :]
    tl.store(dv0_ptr + do_base + rowC[:, None] * DV + colV[None, :], dv0)

    dattn = tl.zeros([C, C], dtype=tl.float32)
    for d in tl.range(0, DV):
        dcol = tl.load(do_ptr + do_base + rowC * DV + d).to(tl.float32)
        vcol = tl.load(vnew_ptr + do_base + rowC * DV + d)
        dattn += dcol[:, None] * vcol[None, :]
    dattn = tl.where(lower, dattn, 0.0)
    tl.store(dattn_ptr + chunk * C * C + rowC[:, None] * C + colC[None, :], dattn)


@triton.jit
def _dn_chunk_op(
    q_ptr, k_ptr, w_ptr, do_ptr, dv0_ptr, dhlocal_ptr, mmat_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    q_base = chunk * C * DK
    do_base = chunk * C * DV

    wk = tl.zeros([DK, DK], dtype=tl.float32)
    for i in tl.range(0, C):
        wrow = tl.load(w_ptr + q_base + i * DK + colK)
        krow = tl.load(k_ptr + q_base + i * DK + colK).to(tl.float32)
        wk += wrow[:, None] * krow[None, :]
    mmat = tl.where(colK[:, None] == colK[None, :], 1.0, 0.0) - wk
    tl.store(mmat_ptr + chunk * DK * DK + colK[:, None] * DK + colK[None, :], mmat)

    dh = tl.zeros([DK, DV], dtype=tl.float32)
    for i in tl.range(0, C):
        qrow = tl.load(q_ptr + q_base + i * DK + colK).to(tl.float32)
        wrow = tl.load(w_ptr + q_base + i * DK + colK)
        dorow = tl.load(do_ptr + do_base + i * DV + colV).to(tl.float32)
        dvrow = tl.load(dv0_ptr + do_base + i * DV + colV)
        dh += qrow[:, None] * dorow[None, :] - wrow[:, None] * dvrow[None, :]
    tl.store(dhlocal_ptr + chunk * DK * DV + colK[:, None] * DV + colV[None, :], dh)


@triton.jit
def _dn_dh_walk(
    dhlocal_ptr, mmat_ptr, dhexit_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    bh = tl.program_id(0)
    rowK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    dh = tl.zeros([DK, DV], dtype=tl.float32)
    for t in tl.range(0, NC):
        c = NC - 1 - t
        chunk = bh * NC + c
        tl.store(dhexit_ptr + chunk * DK * DV + rowK[:, None] * DV + colV[None, :], dh)
        dhl = tl.load(dhlocal_ptr + chunk * DK * DV + rowK[:, None] * DV + colV[None, :])
        mdh = tl.zeros([DK, DV], dtype=tl.float32)
        for j in tl.range(0, DK):
            mcol = tl.load(mmat_ptr + chunk * DK * DK + rowK * DK + j)
            dhrow = tl.load(dhexit_ptr + chunk * DK * DV + j * DV + colV)
            mdh += mcol[:, None] * dhrow[None, :]
        dh = dhl + mdh


@triton.jit
def _dn_grad_dq_dvn(
    do_ptr, q_ptr, k_ptr, S_ptr, dv0_ptr, dattn_ptr, dhexit_ptr,
    dq_ptr, dvn_ptr, dw_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    q_base = chunk * C * DK
    do_base = chunk * C * DV

    kdh = tl.zeros([C, DV], dtype=tl.float32)
    for j in tl.range(0, DK):
        kcol = tl.load(k_ptr + q_base + rowC * DK + j).to(tl.float32)
        dhrow = tl.load(dhexit_ptr + chunk * DK * DV + j * DV + colV)
        kdh += kcol[:, None] * dhrow[None, :]
    dv0 = tl.load(dv0_ptr + do_base + rowC[:, None] * DV + colV[None, :])
    dvn = dv0 + kdh
    tl.store(dvn_ptr + do_base + rowC[:, None] * DV + colV[None, :], dvn)

    acc_dq = tl.zeros([C, DK], dtype=tl.float32)
    for vv in tl.range(0, DV):
        dcol = tl.load(do_ptr + do_base + rowC * DV + vv).to(tl.float32)
        hcol = tl.load(S_ptr + chunk * DK * DV + colK * DV + vv)
        acc_dq += dcol[:, None] * hcol[None, :]
    for j in tl.range(0, C):
        dacol = tl.load(dattn_ptr + chunk * C * C + rowC * C + j)
        krow = tl.load(k_ptr + q_base + j * DK + colK).to(tl.float32)
        acc_dq += dacol[:, None] * krow[None, :]
    tl.store(dq_ptr + q_base + rowC[:, None] * DK + colK[None, :], acc_dq.to(dq_ptr.dtype.element_ty))

    acc_dw = tl.zeros([C, DK], dtype=tl.float32)
    for vv in tl.range(0, DV):
        dvcol = tl.sum(tl.where(colV[None, :] == vv, dvn, 0.0), axis=1)
        hcol = tl.load(S_ptr + chunk * DK * DV + colK * DV + vv)
        acc_dw -= dvcol[:, None] * hcol[None, :]
    tl.store(dw_ptr + q_base + rowC[:, None] * DK + colK[None, :], acc_dw)


@triton.jit
def _dn_wu_bwd(
    beta_ptr, ainv_ptr, dvn_ptr, dw_ptr, duin_ptr, dwin_ptr, dv_out_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colC = rowC
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    k_base = chunk * C * DK
    v_base = chunk * C * DV
    beta = tl.load(beta_ptr + chunk * C + rowC).to(tl.float32)

    duin = tl.zeros([C, DV], dtype=tl.float32)
    for i in tl.range(0, C):
        arow = tl.load(ainv_ptr + chunk * C * C + i * C + colC)
        durow = tl.load(dvn_ptr + v_base + i * DV + colV)
        duin += arow[:, None] * durow[None, :]
    tl.store(duin_ptr + v_base + rowC[:, None] * DV + colV[None, :], duin)
    dv_out = duin * beta[:, None]
    tl.store(dv_out_ptr + v_base + rowC[:, None] * DV + colV[None, :], dv_out.to(dv_out_ptr.dtype.element_ty))

    dwin = tl.zeros([C, DK], dtype=tl.float32)
    for i in tl.range(0, C):
        arow = tl.load(ainv_ptr + chunk * C * C + i * C + colC)
        dwrow = tl.load(dw_ptr + k_base + i * DK + colK)
        dwin += arow[:, None] * dwrow[None, :]
    tl.store(dwin_ptr + k_base + rowC[:, None] * DK + colK[None, :], dwin)


@triton.jit
def _dn_dm(
    k_ptr, v_ptr, beta_ptr, ainv_ptr, dvn_ptr, dw_ptr, dm_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colC = rowC
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    k_base = chunk * C * DK
    v_base = chunk * C * DV
    beta = tl.load(beta_ptr + chunk * C + rowC).to(tl.float32)

    dainv = tl.zeros([C, C], dtype=tl.float32)
    for dd in tl.range(0, DK):
        dwcol = tl.load(dw_ptr + k_base + rowC * DK + dd)
        kcol = tl.load(k_ptr + k_base + rowC * DK + dd).to(tl.float32)
        win_col = kcol * beta
        dainv += dwcol[:, None] * win_col[None, :]
    for dd in tl.range(0, DV):
        dvcol = tl.load(dvn_ptr + v_base + rowC * DV + dd)
        vcol = tl.load(v_ptr + v_base + rowC * DV + dd).to(tl.float32)
        uin_col = vcol * beta
        dainv += dvcol[:, None] * uin_col[None, :]

    tmp = tl.zeros([C, C], dtype=tl.float32)
    for i in tl.range(0, C):
        arow = tl.load(ainv_ptr + chunk * C * C + i * C + colC)
        drow = tl.sum(tl.where(rowC[:, None] == i, dainv, 0.0), axis=0)
        tmp += arow[:, None] * drow[None, :]
    dprod = tl.zeros([C, C], dtype=tl.float32)
    for j in tl.range(0, C):
        tcol = tl.sum(tl.where(colC[None, :] == j, tmp, 0.0), axis=1)
        acol = tl.load(ainv_ptr + chunk * C * C + rowC * C + j)
        dprod += tcol[:, None] * acol[None, :]
    dM = tl.where(rowC[:, None] > colC[None, :], -dprod, 0.0)
    tl.store(dm_ptr + chunk * C * C + rowC[:, None] * C + colC[None, :], dM)


@triton.jit
def _dn_dk_G(
    k_ptr, beta_ptr, dm_ptr, dkpart_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    k_base = chunk * C * DK
    beta = tl.load(beta_ptr + chunk * C + rowC).to(tl.float32)
    acc = tl.zeros([C, DK], dtype=tl.float32)
    for j in tl.range(0, C):
        dmcol = tl.load(dm_ptr + chunk * C * C + rowC * C + j)
        dmrow = tl.load(dm_ptr + chunk * C * C + j * C + rowC)
        bj = tl.load(beta_ptr + chunk * C + j).to(tl.float32)
        scol = beta * dmcol + bj * dmrow
        krow = tl.load(k_ptr + k_base + j * DK + colK).to(tl.float32)
        acc += scol[:, None] * krow[None, :]
    tl.store(dkpart_ptr + k_base + rowC[:, None] * DK + colK[None, :], acc)


@triton.jit
def _dn_dk_add(
    beta_ptr, dwin_ptr, dkpart_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    colK = tl.arange(0, DK)
    k_base = chunk * C * DK
    for i in tl.range(0, C):
        bi = tl.load(beta_ptr + chunk * C + i).to(tl.float32)
        dwinrow = tl.load(dwin_ptr + k_base + i * DK + colK)
        old = tl.load(dkpart_ptr + k_base + i * DK + colK)
        tl.store(dkpart_ptr + k_base + i * DK + colK, old + dwinrow * bi)


@triton.jit
def _dn_dbeta_extra(
    k_ptr, v_ptr, duin_ptr, dwin_ptr, dbeta_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    k_base = chunk * C * DK
    v_base = chunk * C * DV
    db = tl.zeros([C], dtype=tl.float32)
    for dd in tl.range(0, DK):
        dwcol = tl.load(dwin_ptr + k_base + rowC * DK + dd)
        kcol = tl.load(k_ptr + k_base + rowC * DK + dd).to(tl.float32)
        db += dwcol * kcol
    for dd in tl.range(0, DV):
        ducol = tl.load(duin_ptr + v_base + rowC * DV + dd)
        vcol = tl.load(v_ptr + v_base + rowC * DV + dd).to(tl.float32)
        db += ducol * vcol
    tl.store(dbeta_ptr + chunk * C + rowC, db.to(dbeta_ptr.dtype.element_ty))


@triton.jit
def _dn_dbeta_m_rows(
    k_ptr, dm_ptr, dbeta_ptr,
    C: tl.constexpr, DK: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid % C
    chunk = pid // C
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    k_base = chunk * C * DK
    ki = tl.load(k_ptr + k_base + r * DK + colK).to(tl.float32)
    dots = tl.zeros([C], dtype=tl.float32)
    for j in tl.range(0, C):
        kj = tl.load(k_ptr + k_base + j * DK + colK).to(tl.float32)
        dij = tl.sum(ki * kj, axis=0)
        dots += tl.where(rowC == j, dij, 0.0)
    drow = tl.load(dm_ptr + chunk * C * C + r * C + rowC)
    add = tl.sum(drow * dots, axis=0)
    old = tl.load(dbeta_ptr + chunk * C + r).to(tl.float32)
    tl.store(dbeta_ptr + chunk * C + r, (old + add).to(dbeta_ptr.dtype.element_ty))


@triton.jit
def _dn_grad_dk_final(
    q_ptr, vnew_ptr, dattn_ptr, dhexit_ptr, dkpart_ptr, dk_ptr,
    NC, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % NC
    bh = pid // NC
    chunk = bh * NC + c
    rowC = tl.arange(0, C)
    colK = tl.arange(0, DK)
    colV = tl.arange(0, DV)
    q_base = chunk * C * DK
    v_base = chunk * C * DV
    acc = tl.load(dkpart_ptr + q_base + rowC[:, None] * DK + colK[None, :])
    for i in tl.range(0, C):
        darow = tl.load(dattn_ptr + chunk * C * C + i * C + rowC)
        qrow = tl.load(q_ptr + q_base + i * DK + colK).to(tl.float32)
        acc += darow[:, None] * qrow[None, :]
    for vv in tl.range(0, DV):
        vncol = tl.load(vnew_ptr + v_base + rowC * DV + vv)
        dhcol = tl.load(dhexit_ptr + chunk * DK * DV + colK * DV + vv)
        acc += vncol[:, None] * dhcol[None, :]
    tl.store(dk_ptr + q_base + rowC[:, None] * DK + colK[None, :], acc.to(dk_ptr.dtype.element_ty))


def deltanet_chunk_bwd(do, q, k, v, beta, S=None, Aw=None, Au=None, w=None, u=None, chunk_size=64):
    do = do.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    C = int(chunk_size)
    NC = L // C
    assert C == 64, "OpenTile candidate supports chunk_size=64"
    dev = q.device
    BHNC = B * H * NC
    ainv = torch.empty((BHNC, C, C), dtype=torch.float32, device=dev)
    w_buf = torch.empty((B, H, L, DK), dtype=torch.float32, device=dev)
    u_buf = torch.empty((B, H, L, DV), dtype=torch.float32, device=dev)
    S_buf = torch.empty((BHNC, DK, DV), dtype=torch.float32, device=dev)
    vnew = torch.empty((B, H, L, DV), dtype=torch.float32, device=dev)
    dattn = torch.empty((BHNC, C, C), dtype=torch.float32, device=dev)
    dv0 = torch.empty((B, H, L, DV), dtype=torch.float32, device=dev)
    dhlocal = torch.empty((BHNC, DK, DV), dtype=torch.float32, device=dev)
    mmat = torch.empty((BHNC, DK, DK), dtype=torch.float32, device=dev)
    dhexit = torch.empty((BHNC, DK, DV), dtype=torch.float32, device=dev)
    dvn = torch.empty((B, H, L, DV), dtype=torch.float32, device=dev)
    dw = torch.empty((B, H, L, DK), dtype=torch.float32, device=dev)
    duin = torch.empty((B, H, L, DV), dtype=torch.float32, device=dev)
    dwin = torch.empty((B, H, L, DK), dtype=torch.float32, device=dev)
    dkpart = torch.empty((B, H, L, DK), dtype=torch.float32, device=dev)
    dm_buf = torch.empty((BHNC, C, C), dtype=torch.float32, device=dev)
    dq = torch.empty((B, H, L, DK), dtype=q.dtype, device=dev)
    dk = torch.empty((B, H, L, DK), dtype=q.dtype, device=dev)
    dv = torch.empty((B, H, L, DV), dtype=q.dtype, device=dev)
    dbeta = torch.empty((B, H, L), dtype=q.dtype, device=dev)
    kw = dict(C=C, DK=DK, DV=DV, num_warps=4)
    _dn_prepare[(BHNC,)](k, v, beta, ainv, w_buf, u_buf, NC, **kw)
    _dn_fwd_state[(B * H,)](k, w_buf, u_buf, S_buf, vnew, NC, **kw)
    _dn_attn_ops[(BHNC,)](do, q, k, vnew, dattn, dv0, NC, **kw)
    _dn_chunk_op[(BHNC,)](q, k, w_buf, do, dv0, dhlocal, mmat, NC, **kw)
    _dn_dh_walk[(B * H,)](dhlocal, mmat, dhexit, NC, **kw)
    _dn_grad_dq_dvn[(BHNC,)](do, q, k, S_buf, dv0, dattn, dhexit, dq, dvn, dw, NC, **kw)
    _dn_wu_bwd[(BHNC,)](beta, ainv, dvn, dw, duin, dwin, dv, NC, **kw)
    _dn_dm[(BHNC,)](k, v, beta, ainv, dvn, dw, dm_buf, NC, **kw)
    _dn_dk_G[(BHNC,)](k, beta, dm_buf, dkpart, NC, **kw)
    _dn_dk_add[(BHNC,)](beta, dwin, dkpart, NC, **kw)
    _dn_dbeta_extra[(BHNC,)](k, v, duin, dwin, dbeta, NC, **kw)
    _dn_dbeta_m_rows[(BHNC * C,)](k, dm_buf, dbeta, C=C, DK=DK, num_warps=4)
    _dn_grad_dk_final[(BHNC,)](q, vnew, dattn, dhexit, dkpart, dk, NC, **kw)
    return dq, dk, dv, dbeta


def golden_deltanet_chunk_bwd(do, q, k, v, beta, S=None, Aw=None, Au=None, w=None, u=None, chunk_size=64):
    """Independent CPU PyTorch float32 recompute reference for DeltaNet backward."""
    do = torch.as_tensor(do.detach().cpu(), dtype=torch.float32)
    qf = torch.as_tensor(q.detach().cpu(), dtype=torch.float32)
    kf = torch.as_tensor(k.detach().cpu(), dtype=torch.float32)
    vf = torch.as_tensor(v.detach().cpu(), dtype=torch.float32)
    bf = torch.as_tensor(beta.detach().cpu(), dtype=torch.float32)
    B, H, L, DK = qf.shape
    DV = vf.shape[-1]
    C = int(chunk_size)
    NC = L // C
    eye = torch.eye(C, dtype=torch.float32)
    mask = torch.tril(torch.ones((C, C), dtype=torch.float32))
    h = torch.zeros((B, H, DK, DV), dtype=torch.float32)
    cache = []
    for c in range(NC):
        sl = slice(c * C, (c + 1) * C)
        qc = qf[:, :, sl]
        kc = kf[:, :, sl]
        vc = vf[:, :, sl]
        bc = bf[:, :, sl]
        G = torch.einsum("bhik,bhjk->bhij", kc, kc)
        M = bc.unsqueeze(-1) * G
        A = eye + torch.tril(M, diagonal=-1)
        Ai = torch.linalg.inv(A)
        Win = kc * bc.unsqueeze(-1)
        Uin = vc * bc.unsqueeze(-1)
        wc = torch.einsum("bhij,bhjd->bhid", Ai, Win)
        uc = torch.einsum("bhij,bhjd->bhid", Ai, Uin)
        vn = uc - torch.einsum("bhid,bhde->bhie", wc, h)
        attn = torch.einsum("bhid,bhjd->bhij", qc, kc) * mask
        cache.append((Ai, Win, Uin, wc, vn, attn, qc, kc, vc, bc, h.clone()))
        h = h + torch.einsum("bhid,bhie->bhde", kc, vn)
    dq = torch.zeros_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    dbeta = torch.zeros_like(bf)
    dh = torch.zeros((B, H, DK, DV), dtype=torch.float32)
    for c in range(NC - 1, -1, -1):
        Ai, Win, Uin, wc, vn, attn, qc, kc, vc, bc, hc = cache[c]
        sl = slice(c * C, (c + 1) * C)
        doc = do[:, :, sl]
        d_attn = torch.tril(torch.einsum("bhie,bhje->bhij", doc, vn))
        dvn_c = torch.einsum("bhji,bhje->bhie", attn, doc) + torch.einsum("bhid,bhde->bhie", kc, dh)
        dqc = torch.einsum("bhie,bhde->bhid", doc, hc) + torch.einsum("bhij,bhjd->bhid", d_attn, kc)
        dkc = torch.einsum("bhji,bhjd->bhid", d_attn, qc) + torch.einsum("bhie,bhde->bhid", vn, dh)
        dh = dh + torch.einsum("bhjd,bhje->bhde", qc, doc) - torch.einsum("bhjd,bhje->bhde", wc, dvn_c)
        dU = dvn_c
        dW = -torch.einsum("bhie,bhde->bhid", dU, hc)
        dUin = torch.einsum("bhji,bhjd->bhid", Ai, dU)
        dWin = torch.einsum("bhji,bhjd->bhid", Ai, dW)
        dAi = torch.einsum("bhid,bhjd->bhij", dW, Win) + torch.einsum("bhid,bhjd->bhij", dU, Uin)
        dA = -torch.einsum("bhji,bhjk,bhlk->bhil", Ai, dAi, Ai)
        dM = torch.tril(dA, diagonal=-1)
        G = torch.einsum("bhik,bhjk->bhij", kc, kc)
        dbc = (dM * G).sum(-1)
        dG = bc.unsqueeze(-1) * dM
        dkc = dkc + torch.einsum("bhij,bhjd->bhid", dG + dG.transpose(-2, -1), kc)
        dkc = dkc + dWin * bc.unsqueeze(-1)
        dbc = dbc + (dWin * kc).sum(-1) + (dUin * vc).sum(-1)
        dvc = dUin * bc.unsqueeze(-1)
        dq[:, :, sl] = dqc
        dk[:, :, sl] = dkc
        dv[:, :, sl] = dvc
        dbeta[:, :, sl] = dbc
    return dq.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype), dbeta.to(q.dtype)


def _check(B, H, L, DK, DV, dtype=torch.float16, seed=0):
    torch.manual_seed(seed)
    q = (torch.randn(B, H, L, DK) * 0.1).to(dtype)
    k = (torch.randn(B, H, L, DK) * 0.1).to(dtype)
    v = (torch.randn(B, H, L, DV) * 0.1).to(dtype)
    beta = (torch.rand(B, H, L) * 0.5).to(dtype)
    do = (torch.randn(B, H, L, DV) * 0.1).to(dtype)
    NC = L // 64
    null = None
    dev = torch.device("npu")
    dq, dk, dv, dbeta = deltanet_chunk_bwd(
        do.to(dev), q.to(dev), k.to(dev), v.to(dev), beta.to(dev),
        null, null, null, null, null, chunk_size=64,
    )
    rdq, rdk, rdv, rdbeta = golden_deltanet_chunk_bwd(do, q, k, v, beta, chunk_size=64)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    for got, ref in ((dq, rdq), (dk, rdk), (dv, rdv), (dbeta, rdbeta)):
        torch.testing.assert_close(got.cpu().float(), ref.float(), atol=tol, rtol=tol)


def run_L0():
    _check(1, 1, 128, 64, 64, torch.float16, seed=1)


def run_L1():
    _check(1, 2, 256, 64, 64, torch.bfloat16, seed=2)
    _check(1, 1, 128, 128, 128, torch.bfloat16, seed=3)


def run_L2():
    _check(2, 1, 256, 64, 64, torch.float16, seed=4)


def run_boundary():
    _check(1, 1, 64, 64, 64, torch.float16, seed=5)
    _check(1, 1, 192, 64, 64, torch.bfloat16, seed=6)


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

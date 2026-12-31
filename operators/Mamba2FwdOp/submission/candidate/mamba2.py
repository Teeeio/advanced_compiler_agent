"""OpenTileIR/Triton implementation of Mamba2FwdOp (Mamba-2 SSD forward).

Semantics follow ``workloads/mamba.py::mamba2_fwd_ref`` (manifest mamba.yaml):

    dt_val   = softplus(dt + dt_bias)          (fp32, clamp >= 0)
    dA       = dt_val * A                      (fp32, A <= 0)
    dA_cs    = cumsum over the chunk           (fp32, inclusive)
    decay    = exp(dA_end - dA_cs)             (fp32)
    wx       = x * (decay * dt_val)            (fp32)
    chunk_state[h] = sum_q wx[q, p] * B[q, n]  (fp32)
    scale[c] = exp(dA_cs[Q-1])
    s        = initial_states if present else 0
    prev[c]  = s;  s = scale[c] * s + chunk_state[c];  final_states = s
    y[q,p]   = exp(dA_cs[q]) * sum_n C[q,n] * prev[n,p]
             + sum_{s<=q} (C[q].B[s]) * exp(dA_cs[q]-dA_cs[s]) * dt_val[s] * x[s,p]

The state is kept in the transposed layout ``[N, P]`` so every matmul in the
hot path is a plain row-major ``tl.dot(A, B)`` (no transposes); only the two
boundary layout changes (initial_states / final_states ``[P, N]``) use a small
transpose kernel.

One OpenTileAS constraint shapes the code: a 2-D tile whose row stride differs
from its width (e.g. ``x[..., h, :]`` of a ``[S, H, P]`` tensor) is only safe
when it goes straight into ``tl.dot``; feeding such a tile through vector
arithmetic first produced wrong results for grid > 1 on this toolchain
(``scratch-ot-mamba2/probe11.py``).  ``x`` is therefore materialised once as
``xt[B, H, S, P]`` (row-contiguous per head) and ``cb`` is stored in 64x64
blocks, so every vector-processed dot operand is a contiguous tile.

Kernels (one launch each, fp32 accumulation everywhere):

  1. ``_prep_kernel``       (b, h, c)      dt -> dA_cs / dt_out / w / exp(dA) / scale
  2. ``_xt_kernel``         (b, h, c)      x -> xt[B,H,S,P] fp16 (contiguous rows)
  3. ``_btrans_kernel``     (b, c, g, qb)  B -> B^T  (shared by the group's heads)
  4. ``_coupling_kernel``   (b, c, g, qb)  cb = tril(C B^T), 64x64 blocked
  5. ``_chunk_state_kernel`` (b, h, c)     chunk_state^T = B^T @ (w * x)   -> fp16
  6. ``_passing_kernel``    (b, h, n-blk)  inter-chunk recurrence -> prev fp16, final fp32
  7. ``_y_kernel``          (b, h, c, qb)  y_hist + y_intra -> fp32 y

Dot operands are fp16, accumulators fp32: bf16 inputs are promoted to fp16 for
the dots (more mantissa bits; the workloads' values are far inside fp16 range).
For the y_intra decay, the 64/128-row blocks strictly below the diagonal use
the exact factorisation
``exp(dA_q - dA_s) = exp(dA_q - dA_ref) * exp(dA_ref - dA_s)`` with ``dA_ref``
the last row of the s-block (both factors are <= 1 because dA_cs is
non-increasing), while the diagonal block evaluates the masked exponential
directly (the workloads' within-block decays reach e^-232, so any factorisation
with a reference outside the block would overflow).

Tunables (env, for A/B only; defaults are the measured choice):
  OTM2_BQ / OTM2_BS  y-kernel row/column block (default 128, must be equal and
                     divide Q)
  OTM2_BN            state-passing N block (default 16)
  OTM2_QT            xt transpose tile rows (default Q)
  OTM2_WARPS         num_warps for prep/xt/y (default 4)
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _prep_kernel(
    dt_ptr, A_ptr, bias_ptr, dAcs_ptr, dtout_ptr, w_ptr, edA_ptr, sc_ptr,
    S, H, NC,
    Q: tl.constexpr, HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // NC
    c = pid % NC
    h = bh % H
    b = bh // H
    offs = tl.arange(0, Q)
    row = c * Q + offs
    b64 = b.to(tl.int64)
    dt = tl.load(dt_ptr + (b64 * S + row) * H + h).to(tl.float32)
    a = tl.load(A_ptr + h)
    if HAS_BIAS:
        dt = dt + tl.load(bias_ptr + h)
    if SOFTPLUS:
        dt = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
    dt = tl.maximum(dt, 0.0)
    dA = dt * a
    cs = tl.cumsum(dA, axis=0)
    end = tl.sum(tl.where(offs == Q - 1, cs, 0.0), axis=0)
    w = tl.exp(end - cs) * dt
    edA = tl.exp(cs)
    base = (bh * NC + c) * Q + offs
    tl.store(dAcs_ptr + base, cs)
    tl.store(dtout_ptr + base, dt)
    tl.store(w_ptr + base, w)
    tl.store(edA_ptr + base, edA)
    tl.store(sc_ptr + bh * NC + c, tl.exp(end))


@triton.jit
def _xt_kernel(
    x_ptr, xt_ptr, S, H, NC,
    P: tl.constexpr, Q: tl.constexpr, QT: tl.constexpr,
):
    # x [B, S, H, P] (FP16/BF16 input) -> xt [B, H, S, P] fp16, contiguous rows
    pid = tl.program_id(0)
    qt = tl.program_id(1)
    bh = pid // NC
    c = pid % NC
    h = bh % H
    b = bh // H
    b64 = b.to(tl.int64)
    q = qt * QT + tl.arange(0, QT)
    p = tl.arange(0, P)
    v = tl.load(x_ptr + ((b64 * S + c * Q + q)[:, None] * H + h) * P + p[None, :])
    tl.store(
        xt_ptr + ((b64 * H + h) * S + c * Q + q)[:, None] * P + p[None, :],
        v.to(tl.float16),
    )


@triton.jit
def _btrans_kernel(
    B_ptr, Bt_ptr, S, G, NC,
    N: tl.constexpr, Q: tl.constexpr, QB: tl.constexpr,
):
    pid = tl.program_id(0)
    qb = tl.program_id(1)
    c = pid % NC
    rest = pid // NC
    g = rest % G
    b = rest // G
    b64 = b.to(tl.int64)
    q = qb * QB + tl.arange(0, QB)
    s = c * Q + q
    n = tl.arange(0, N)
    B = tl.load(B_ptr + ((b64 * S + s)[:, None] * G + g) * N + n[None, :])
    base = ((b64 * NC + c) * G + g) * N * Q
    tl.store(Bt_ptr + base + n[:, None] * Q + q[None, :], tl.trans(B).to(tl.float16))


@triton.jit
def _coupling_kernel(
    C_ptr, Bt_ptr, cb_ptr, S, G, NC,
    N: tl.constexpr, Q: tl.constexpr, BQR: tl.constexpr, BQC: tl.constexpr,
):
    # cb stored blocked: [B, NC, G, Q/BQR, Q/BQC, BQR, BQC] (each tile contiguous)
    pid = tl.program_id(0)
    qbr = tl.program_id(1)
    c = pid % NC
    rest = pid // NC
    g = rest % G
    b = rest // G
    b64 = b.to(tl.int64)
    rows = qbr * BQR + tl.arange(0, BQR)
    n = tl.arange(0, N)
    C = tl.load(C_ptr + ((b64 * S + c * Q + rows)[:, None] * G + g) * N + n[None, :])
    C = C.to(tl.float16)
    bt_base = ((b64 * NC + c) * G + g) * N * Q
    cb_base = ((b64 * NC + c) * G + g) * (Q // BQR) * (Q // BQC) * BQR * BQC
    for qbc in tl.range(0, Q // BQC):
        cols = qbc * BQC + tl.arange(0, BQC)
        bt = tl.load(Bt_ptr + bt_base + n[:, None] * Q + cols[None, :])
        cb = tl.dot(C, bt)
        mask = cols[None, :] <= rows[:, None]
        cb = tl.where(mask, cb, 0.0)
        dst = cb_base + (qbr * (Q // BQC) + qbc) * BQR * BQC
        tl.store(
            cb_ptr + dst + tl.arange(0, BQR)[:, None] * BQC + tl.arange(0, BQC)[None, :],
            cb.to(tl.float16),
        )


@triton.jit
def _chunk_state_kernel(
    Bt_ptr, w_ptr, xt_ptr, cs_ptr, S, H, G, NC, hpg,
    N: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // NC
    c = pid % NC
    h = bh % H
    b = bh // H
    b64 = b.to(tl.int64)
    g = h // hpg
    q = tl.arange(0, Q)
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    w = tl.load(w_ptr + (bh * NC + c) * Q + q)
    # xt layout [B, H, S, P], row-contiguous per head
    xt = tl.load(xt_ptr + ((b64 * H + h) * S + c * Q + q)[:, None] * P + p[None, :])
    wx = (w[:, None] * xt.to(tl.float32)).to(tl.float16)
    bt = tl.load(
        Bt_ptr + ((b64 * NC + c) * G + g) * N * Q + n[:, None] * Q + q[None, :]
    )
    cs = tl.dot(bt, wx)  # [N, P] fp32
    # cs layout [B, H, NC, N, P]
    tl.store(
        cs_ptr + ((b64 * H + h) * NC + c) * N * P + n[:, None] * P + p[None, :],
        cs.to(tl.float16),
    )


@triton.jit
def _passing_kernel(
    cs_ptr, sc_ptr, init_ptr, prev_ptr, finalN_ptr, NC,
    N: tl.constexpr, P: tl.constexpr, BN: tl.constexpr, HAS_INIT: tl.constexpr,
):
    pid = tl.program_id(0)
    nblk = N // BN
    bh = pid // nblk
    nb = pid % nblk
    n = nb * BN + tl.arange(0, BN)
    p = tl.arange(0, P)
    off = n[:, None] * P + p[None, :]
    base = bh * NC * N * P
    if HAS_INIT:
        # init_ptr is [B, H, N, P] (transposed from the op's [P, N])
        s = tl.load(init_ptr + bh * N * P + off).to(tl.float32)
    else:
        s = tl.zeros((BN, P), dtype=tl.float32)
    for c in tl.range(0, NC):
        sc = tl.load(sc_ptr + bh * NC + c)
        u = tl.load(cs_ptr + base + c * N * P + off).to(tl.float32)
        new_s = sc * s + u
        tl.store(prev_ptr + base + c * N * P + off, s.to(tl.float16))
        s = new_s
    tl.store(finalN_ptr + bh * N * P + off, s)


@triton.jit
def _y_kernel(
    C_ptr, prev_ptr, cb_ptr, dAcs_ptr, dtout_ptr, edA_ptr, xt_ptr, y_ptr,
    S, H, NC,
    N: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
    BQ: tl.constexpr, BS: tl.constexpr,
):
    pid = tl.program_id(0)
    nqb = Q // BQ
    qb = pid % nqb
    rest = pid // nqb
    c = rest % NC
    bh = rest // NC
    h = bh % H
    b = bh // H
    b64 = b.to(tl.int64)
    rows = qb * BQ + tl.arange(0, BQ)
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    bb = tl.arange(0, BS)
    ebase = (bh * NC + c) * Q

    # y_hist = exp(dA_cs[q]) * C @ prev
    C = tl.load(C_ptr + ((b64 * S + c * Q + rows)[:, None]) * N + n[None, :])
    C = C.to(tl.float16)
    prev = tl.load(
        prev_ptr + ((b64 * H + h) * NC + c) * N * P + n[:, None] * P + p[None, :]
    )
    y = tl.dot(C, prev)
    ed = tl.load(edA_ptr + ebase + rows)
    y = y * ed[:, None]

    # y_intra = sum_{s<=q} cb[q,s] * exp(dA[q]-dA[s]) * dt[s] * x[s,:]
    # dA_cs is non-increasing (A <= 0, dt >= 0), so for an s-block strictly
    # before the q-block every valid decay factorises exactly into two <= 1
    # pieces with the s-block's last row as reference:
    #   exp(dA[q]-dA[s]) = exp(dA[q]-dA[ref]) * exp(dA[ref]-dA[s]).
    # The diagonal block is evaluated directly (masked s <= q), which keeps the
    # factorisation exact without any huge intermediate for extreme decays.
    dAq = tl.load(dAcs_ptr + ebase + rows)
    blk = tl.arange(0, BQ)[:, None] * BS + bb[None, :]
    cb_base = (b64 * NC + c) * (Q // BQ) * (Q // BS) * BQ * BS
    xt_base = (b64 * H + h) * S + c * Q
    for sb in tl.range(0, qb):
        sidx = sb * BS + bb
        dref = tl.load(dAcs_ptr + ebase + (sb + 1) * BS - 1)
        dAs = tl.load(dAcs_ptr + ebase + sidx)
        dts = tl.load(dtout_ptr + ebase + sidx)
        aq = tl.exp(tl.minimum(dAq - dref, 0.0))
        bs = tl.exp(tl.minimum(dref - dAs, 0.0))
        cb = tl.load(cb_ptr + cb_base + (qb * (Q // BS) + sb) * BQ * BS + blk)
        lcb = cb.to(tl.float32) * aq[:, None] * bs[None, :] * dts[None, :]
        x = tl.load(xt_ptr + (xt_base + sidx)[:, None] * P + p[None, :])
        y = tl.dot(lcb.to(tl.float16), x, acc=y)
    # diagonal block: s in [qb*BS, (qb+1)*BS), mask s <= q
    sidx = qb * BS + bb
    dAs = tl.load(dAcs_ptr + ebase + sidx)
    dts = tl.load(dtout_ptr + ebase + sidx)
    cb = tl.load(cb_ptr + cb_base + (qb * (Q // BS) + qb) * BQ * BS + blk)
    decay = tl.exp(tl.minimum(dAq[:, None] - dAs[None, :], 0.0))
    mask = rows[:, None] >= sidx[None, :]
    lcb = tl.where(mask, cb.to(tl.float32) * decay * dts[None, :], 0.0)
    x = tl.load(xt_ptr + (xt_base + sidx)[:, None] * P + p[None, :])
    y = tl.dot(lcb.to(tl.float16), x, acc=y)

    tl.store(
        y_ptr + ((b64 * S + c * Q + rows)[:, None] * H + h) * P + p[None, :],
        y,
    )


@triton.jit
def _transpose_kernel(src_ptr, dst_ptr, R: tl.constexpr, C: tl.constexpr):
    bh = tl.program_id(0)
    r = tl.arange(0, R)
    c = tl.arange(0, C)
    x = tl.load(src_ptr + bh * R * C + r[:, None] * C + c[None, :])
    tl.store(dst_ptr + bh * C * R + c[:, None] * R + r[None, :], tl.trans(x))


def mamba2_fwd(x, dt, A, Bmat, Cmat, dt_bias=None, initial_states=None,
               chunk_size=256, dt_softplus=True, num_warps=4):
    """Mamba-2 SSD forward pass; returns (y fp32, final_states fp32)."""
    x = x.contiguous()
    dt = dt.contiguous()
    A = A.contiguous()
    Bmat = Bmat.contiguous()
    Cmat = Cmat.contiguous()
    Bsz, S, H, P = x.shape
    G = Bmat.shape[2]
    N = Bmat.shape[3]
    Q = int(chunk_size)
    if S % Q or Q % 128 or N % 16 or P % 16 or H % G or G != 1:
        raise NotImplementedError(
            f"mamba2 OT pilot: unsupported shape S={S} Q={Q} H={H} P={P} N={N} G={G}"
        )
    NC = S // Q
    hpg = H // G
    dev = x.device
    has_bias = dt_bias is not None
    has_init = initial_states is not None
    bias = dt_bias.contiguous() if has_bias else A
    initp = initial_states.contiguous().to(torch.float32) if has_init else None

    dAcs = torch.empty((Bsz * H * NC * Q,), dtype=torch.float32, device=dev)
    dtout = torch.empty((Bsz * H * NC * Q,), dtype=torch.float32, device=dev)
    w = torch.empty((Bsz * H * NC * Q,), dtype=torch.float32, device=dev)
    edA = torch.empty((Bsz * H * NC * Q,), dtype=torch.float32, device=dev)
    scale = torch.empty((Bsz * H * NC,), dtype=torch.float32, device=dev)
    xt = torch.empty((Bsz * H * S * P,), dtype=torch.float16, device=dev)
    Bt = torch.empty((Bsz * NC * G * N * Q,), dtype=torch.float16, device=dev)
    cb = torch.empty((Bsz * NC * G * Q * Q,), dtype=torch.float16, device=dev)
    cs = torch.empty((Bsz * H * NC * N * P,), dtype=torch.float16, device=dev)
    prev = torch.empty((Bsz * H * NC * N * P,), dtype=torch.float16, device=dev)
    finalN = torch.empty((Bsz * H * N * P,), dtype=torch.float32, device=dev)
    initN = torch.empty((Bsz * H * N * P,), dtype=torch.float32, device=dev) if has_init else finalN
    y = torch.empty((Bsz, S, H, P), dtype=torch.float32, device=dev)
    final = torch.empty((Bsz, H, P, N), dtype=torch.float32, device=dev)

    BQ = int(os.environ.get("OTM2_BQ", "128"))
    BS = int(os.environ.get("OTM2_BS", str(BQ)))
    QB = int(os.environ.get("OTM2_QB", "128"))
    BN = int(os.environ.get("OTM2_BN", "16"))
    QT = int(os.environ.get("OTM2_QT", str(Q)))
    NW = int(os.environ.get("OTM2_WARPS", str(num_warps)))

    _prep_kernel[(Bsz * H * NC,)](
        dt, A, bias, dAcs, dtout, w, edA, scale,
        S, H, NC,
        Q=Q, HAS_BIAS=has_bias, SOFTPLUS=bool(dt_softplus), num_warps=NW,
    )
    _xt_kernel[(Bsz * H * NC, Q // QT)](x, xt, S, H, NC, P=P, Q=Q, QT=QT, num_warps=NW)
    _btrans_kernel[(Bsz * NC * G, Q // QB)](
        Bmat, Bt, S, G, NC, N=N, Q=Q, QB=QB, num_warps=num_warps,
    )
    _coupling_kernel[(Bsz * NC * G, Q // BQ)](
        Cmat, Bt, cb, S, G, NC, N=N, Q=Q, BQR=BQ, BQC=BS, num_warps=num_warps,
    )
    _chunk_state_kernel[(Bsz * H * NC,)](
        Bt, w, xt, cs, S, H, G, NC, hpg,
        N=N, P=P, Q=Q, num_warps=num_warps,
    )
    if has_init:
        _transpose_kernel[(Bsz * H,)](initp, initN, R=P, C=N, num_warps=num_warps)
    _passing_kernel[(Bsz * H * (N // BN),)](
        cs, scale, initN, prev, finalN, NC,
        N=N, P=P, BN=BN, HAS_INIT=has_init, num_warps=num_warps,
    )
    _y_kernel[(Bsz * H * NC * (Q // BQ),)](
        Cmat, prev, cb, dAcs, dtout, edA, xt, y,
        S, H, NC,
        N=N, P=P, Q=Q, BQ=BQ, BS=BS, num_warps=NW,
    )
    _transpose_kernel[(Bsz * H,)](finalN, final, R=N, C=P, num_warps=num_warps)
    return y, final

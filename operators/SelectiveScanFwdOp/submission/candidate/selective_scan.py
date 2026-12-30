"""OpenTileIR/Triton implementation of SelectiveScanFwdOp (Mamba-1 S6 forward).

Official semantics (workloads/mamba.py ``selective_scan_ref``)::

    dt[d, t] = softplus(delta[d, t] + delta_bias[d])       # or delta + bias
    h[t, d, n] = exp(dt[d, t] * A[d, n]) * h[t-1, d, n]
                 + (dt[d, t] * u[d, t]) * B_in[g, n, t]
    y[d, t] = (sum_n C_in[g, n, t] * h[t, d, n] + D_in[d] * u[d, t]) * silu(z[d, t])
    g = d // (D / G)

``h`` starts from ``initial_states`` (fp32) or zeros and restarts from zero at
every token whose ``seq_idx`` differs from the previous one; ``final_states`` is
the state after the last token.  Every product and sum is float32 and ``y`` is
rounded once to the input dtype.

Design (first OpenTileIR pilot, one Triton kernel):

  * one program per ``(batch, channel-block)``; the block owns ``DB`` channels
    of one group, so a block's state is ``[N, DB]`` (fp32): the last axis,
    ``DB`` (= 64 lanes of a vector register), is the vector lane and ``N`` is a
    loop of rows.  With this orientation the state update is ``N`` full-width
    vector instructions and the readout ``sum_n`` is a loop of full-width
    ``vadd``s; the other orientation (``[DB, N]``, N in the lanes) makes the
    backend emit a padded one-channel-per-vector loop (measured 1.5-2x slower).
  * the token loop is serial (the recurrence is).  ``u``/``delta``/``z`` are
    read as contiguous ``[DB]`` vectors; for ``T > 1`` the wrapper makes
    ``[B, T, D]`` copies (and ``[B, G, T, N]`` copies of ``B``/``C``) so the
    per-token loads are vector loads.  For ``T == 1`` the two layouts are the
    same addresses, so the decode cases take the copy-free path.  The output
    is written in the official ``[B, D, T]`` layout in both cases.
  * ``A``/``initial_states``/``final_states`` are ``[D, N]`` / ``[B, D, N]``;
    they are loaded/stored as contiguous ``[DB, N]`` rows and transposed once
    per program (``tl.trans``), which is much cheaper than the strided access
    the ``[N, DB]`` state layout would otherwise need, and it lets decode keep
    the contiguous state traffic.
  * ``DB`` is picked from the shape: largest power of two ``<= 256`` (``<= 128``
    when ``N > 16``, keeping the state tile at most 4096 fp32) that divides
    ``D`` and still leaves at least 24 programs (``B * D / DB``) for the vector
    cores.  Measured on the official 9 shapes: 256 for bare/decode-b64, 128 for
    the 2.8b/1.4b/grouped/packed cases, 64 for mamba-130m.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _selective_scan_kernel(
    u_ptr,
    delta_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    bias_ptr,
    seq_ptr,
    init_ptr,
    y_ptr,
    fs_ptr,
    T,
    D,
    PER_GROUP,
    NBLK,
    N: tl.constexpr,
    G: tl.constexpr,
    DB: tl.constexpr,
    UTC: tl.constexpr,
    BC_TN: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    HAS_INIT: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    LU: tl.constexpr,
    NS: tl.constexpr,
):
    pid = tl.program_id(0)
    per_bg = G * NBLK
    b = pid // per_bg
    rem = pid - b * per_bg
    g = rem // NBLK
    db = rem - g * NBLK

    d = (g * PER_GROUP + db * DB) + tl.arange(0, DB)  # [DB]
    n = tl.arange(0, N)  # [N]

    td = T * D
    u_base = b * td
    bc_base = b * (G * T * N) + g * (T * N)
    state_off_bn = b * (D * N) + d[:, None] * N + n[None, :]  # [DB, N]

    # A/initial/final are [D, N] / [B, D, N] contiguous row-wise; the state
    # tile is [N, DB], so transpose once per program.
    A_t = tl.trans(tl.load(A_ptr + d[:, None] * N + n[None, :]))  # [N, DB]
    if HAS_INIT:
        h = tl.trans(tl.load(init_ptr + state_off_bn).to(tl.float32))
    else:
        h = tl.zeros([N, DB], dtype=tl.float32)
    if HAS_BIAS:
        bias_v = tl.load(bias_ptr + d)  # [DB]
    if HAS_D:
        D_v = tl.load(D_ptr + d)  # [DB]

    for t in tl.range(0, T, num_stages=NS, loop_unroll_factor=LU):
        if UTC:
            tok = u_base + t * D + d
            u_t = tl.load(u_ptr + tok).to(tl.float32)  # [DB]
            dl = tl.load(delta_ptr + tok).to(tl.float32)
        else:
            tok = u_base + d * T + t
            u_t = tl.load(u_ptr + tok).to(tl.float32)
            dl = tl.load(delta_ptr + tok).to(tl.float32)
        if HAS_BIAS:
            dl = dl + bias_v
        if SOFTPLUS:
            dl = tl.where(dl > 20.0, dl, tl.log(1.0 + tl.exp(dl)))
        du = dl * u_t

        if BC_TN:
            bc_off = bc_base + t * N + n
        else:
            bc_off = bc_base + n * T + t
        bvec = tl.load(B_ptr + bc_off).to(tl.float32)  # [N]
        cvec = tl.load(C_ptr + bc_off).to(tl.float32)

        if HAS_SEQ:
            sp = seq_ptr + b * T
            s_cur = tl.load(sp + t)
            s_prev = tl.load(sp + t - 1, mask=t > 0, other=s_cur)
            h = tl.where((t > 0) & (s_cur != s_prev), 0.0, h)

        h = tl.exp(dl[None, :] * A_t) * h + du[None, :] * bvec[:, None]
        yv = tl.sum(h * cvec[:, None], axis=0)  # [DB]
        if HAS_D:
            yv = yv + D_v * u_t
        if HAS_Z:
            if UTC:
                z_t = tl.load(z_ptr + u_base + t * D + d).to(tl.float32)
            else:
                z_t = tl.load(z_ptr + u_base + d * T + t).to(tl.float32)
            yv = yv * (z_t / (1.0 + tl.exp(-z_t)))
        if UTC:
            tl.store(y_ptr + u_base + t * D + d, yv)
        else:
            tl.store(y_ptr + u_base + d * T + t, yv)

    tl.store(fs_ptr + state_off_bn, tl.trans(h))


def _pick_db(B, D, N):
    """Largest power-of-two channel block (<= 256; <= 128 for N > 16) that
    divides D and keeps at least 24 programs for the vector cores."""
    cap = 256 if N <= 16 else 128
    db = cap
    while db > 1:
        if D % db == 0 and B * (D // db) >= 24:
            return db
        db //= 2
    return 1


def selective_scan(
    u,
    delta,
    A,
    B_in,
    C_in,
    D_in=None,
    z=None,
    delta_bias=None,
    seq_idx=None,
    initial_states=None,
    delta_softplus=True,
    db=None,
    lu=1,
    ns=1,
    num_warps=4,
):
    """Selective scan forward; returns ``(y, final_states)``.

    ``db``/``lu``/``ns``/``num_warps`` are tuning knobs (channel block,
    loop-unroll factor, loop pipeline stages, warps); ``db=None`` uses the
    shape heuristic.
    """
    B, D, T = u.shape
    G = B_in.shape[1]
    N = A.shape[1]
    if N & (N - 1) or N > 128:
        raise NotImplementedError(f"N={N} must be a power of two <= 128")
    per_group = D // G
    DB = _pick_db(B, D, N) if db is None else db
    if per_group % DB != 0:
        raise NotImplementedError(f"DB={DB} does not divide D/G={per_group}")
    nblk = per_group // DB
    grid = (B * G * nblk,)

    dev = u.device
    fs = torch.empty((B, D, N), dtype=torch.float32, device=dev)

    use_copy = T > 1
    if use_copy:
        # [B, D, T] -> [B, T, D] so a per-token channel vector is contiguous.
        u_k = u.transpose(1, 2).contiguous()
        delta_k = delta.transpose(1, 2).contiguous()
        z_k = z.transpose(1, 2).contiguous() if z is not None else z
        # [B, G, N, T] -> [B, G, T, N] (tiny tensors).
        B_k = B_in.transpose(2, 3).contiguous()
        C_k = C_in.transpose(2, 3).contiguous()
        y_k = torch.empty((B, T, D), dtype=u.dtype, device=dev)
        utc, bc_tn = True, True
    else:
        # T == 1: both layouts are the same addresses; no copies.
        u_k, delta_k, B_k, C_k, z_k = u, delta, B_in, C_in, z
        y_k = torch.empty((B, D, T), dtype=u.dtype, device=dev)
        utc, bc_tn = False, False

    init_k = initial_states if initial_states is not None else y_k
    _selective_scan_kernel[grid](
        u_k,
        delta_k,
        A,
        B_k,
        C_k,
        D_in if D_in is not None else A.reshape(-1),
        z_k if z_k is not None else A.reshape(-1),
        delta_bias if delta_bias is not None else A.reshape(-1),
        seq_idx if seq_idx is not None else A.reshape(-1),
        init_k,
        y_k,
        fs,
        T,
        D,
        per_group,
        nblk,
        N=N,
        G=G,
        DB=DB,
        UTC=utc,
        BC_TN=bc_tn,
        HAS_D=D_in is not None,
        HAS_Z=z is not None,
        HAS_BIAS=delta_bias is not None,
        HAS_SEQ=seq_idx is not None,
        HAS_INIT=initial_states is not None,
        SOFTPLUS=bool(delta_softplus),
        LU=int(lu),
        NS=int(ns),
        num_warps=int(num_warps),
    )
    if use_copy:
        y = y_k.transpose(1, 2).contiguous()
    else:
        y = y_k
    return y, fs

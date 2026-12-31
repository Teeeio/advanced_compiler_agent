"""OpenTileIR/Triton GDNFwdOp: gated delta rule recurrence (decode/prefill/varlen)."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _gdn_recurrence_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    init_state_ptr, out_ptr, final_state_ptr,
    cu_ptr, a_log_ptr, dt_bias_ptr,
    T_TOK: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    NUM_SEQS: tl.constexpr, START_PTR_KIND: tl.constexpr,
    HAS_INIT: tl.constexpr, IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr, USE_BETA_SIG: tl.constexpr,
    ALLOW_NEG: tl.constexpr, L2NORM: tl.constexpr,
    STATE_V_FIRST: tl.constexpr, SCALE: tl.constexpr,
    SEQ_LEN: tl.constexpr,
):
    r = tl.program_id(0)
    hv = tl.program_id(1)
    vb = tl.program_id(2)
    group = HV // H
    hk = hv // group
    if IS_VARLEN:
        start = tl.load(cu_ptr + r)
        end = tl.load(cu_ptr + r + 1)
    else:
        start = r * SEQ_LEN
        end = start + SEQ_LEN
    offs_k = tl.arange(0, K)
    offs_v = vb * BV + tl.arange(0, BV)
    vmask = offs_v < V
    state = tl.zeros([K, BV], dtype=tl.float32)
    if HAS_INIT:
        if STATE_V_FIRST:
            init_off = ((r * HV + hv) * V + offs_v[None, :]) * K + offs_k[:, None]
        else:
            init_off = ((r * HV + hv) * K + offs_k[:, None]) * V + offs_v[None, :]
        state = tl.load(
            init_state_ptr + init_off,
            mask=vmask[None, :],
            other=0.0,
        ).to(tl.float32)

    a_log = 0.0
    dt_bias = 0.0
    if USE_GATE:
        a_log = tl.load(a_log_ptr + hv)
        dt_bias = tl.load(dt_bias_ptr + hv)

    for p in tl.range(start, end):
        q = tl.load(q_ptr + (p * H + hk) * K + offs_k).to(tl.float32)
        k = tl.load(k_ptr + (p * H + hk) * K + offs_k).to(tl.float32)
        v = tl.load(v_ptr + (p * HV + hv) * V + offs_v, mask=vmask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + p * HV + hv).to(tl.float32)
        beta_raw = tl.load(beta_ptr + p * HV + hv).to(tl.float32)

        if USE_GATE:
            softplus = tl.log(1.0 + tl.exp(g_raw + dt_bias))
            g_log = -tl.exp(a_log) * softplus
        else:
            g_log = g_raw
        if USE_BETA_SIG:
            beta = 1.0 / (1.0 + tl.exp(-beta_raw))
            if ALLOW_NEG:
                beta = 2.0 * beta
        else:
            beta = beta_raw
        if L2NORM:
            q_ss = tl.sum(q * q, axis=0)
            k_ss = tl.sum(k * k, axis=0)
            q = q * tl.rsqrt(q_ss + 1.0e-6)
            k = k * tl.rsqrt(k_ss + 1.0e-6)
        q = q * SCALE
        decay = tl.exp(g_log)
        old_value = tl.sum(state * k[:, None], axis=0)
        value = beta * (v - decay * old_value)
        state = decay * state + k[:, None] * value[None, :]
        o = tl.sum(q[:, None] * state, axis=0)
        tl.store(out_ptr + (p * HV + hv) * V + offs_v, o.to(out_ptr.dtype.element_ty), mask=vmask)

    if STATE_V_FIRST:
        out_off = ((r * HV + hv) * V + offs_v[None, :]) * K + offs_k[:, None]
    else:
        out_off = ((r * HV + hv) * K + offs_k[:, None]) * V + offs_v[None, :]
    tl.store(final_state_ptr + out_off, state, mask=vmask[None, :])


@triton.jit
def _gdn_recurrence_stateT_kernel(
    q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr,
    init_state_ptr, out_ptr, final_state_ptr,
    cu_ptr, a_log_ptr, dt_bias_ptr,
    T_TOK: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    NUM_SEQS: tl.constexpr, START_PTR_KIND: tl.constexpr,
    HAS_INIT: tl.constexpr, IS_VARLEN: tl.constexpr,
    USE_GATE: tl.constexpr, USE_BETA_SIG: tl.constexpr,
    ALLOW_NEG: tl.constexpr, L2NORM: tl.constexpr,
    STATE_V_FIRST: tl.constexpr, SCALE: tl.constexpr,
    SEQ_LEN: tl.constexpr,
):
    r = tl.program_id(0)
    hv = tl.program_id(1)
    vb = tl.program_id(2)
    group = HV // H
    hk = hv // group
    if IS_VARLEN:
        start = tl.load(cu_ptr + r)
        end = tl.load(cu_ptr + r + 1)
    else:
        start = r * SEQ_LEN
        end = start + SEQ_LEN
    offs_k = tl.arange(0, K)
    offs_v = vb * BV + tl.arange(0, BV)
    vmask = offs_v < V
    state = tl.zeros([BV, K], dtype=tl.float32)
    if HAS_INIT:
        if STATE_V_FIRST:
            init_off = ((r * HV + hv) * V + offs_v[:, None]) * K + offs_k[None, :]
        else:
            init_off = ((r * HV + hv) * K + offs_k[None, :]) * V + offs_v[:, None]
        state = tl.load(
            init_state_ptr + init_off,
            mask=vmask[:, None],
            other=0.0,
        ).to(tl.float32)

    a_log = 0.0
    dt_bias = 0.0
    if USE_GATE:
        a_log = tl.load(a_log_ptr + hv)
        dt_bias = tl.load(dt_bias_ptr + hv)

    for p in tl.range(start, end):
        q = tl.load(q_ptr + (p * H + hk) * K + offs_k).to(tl.float32)
        k = tl.load(k_ptr + (p * H + hk) * K + offs_k).to(tl.float32)
        v = tl.load(v_ptr + (p * HV + hv) * V + offs_v, mask=vmask, other=0.0).to(tl.float32)
        g_raw = tl.load(g_ptr + p * HV + hv).to(tl.float32)
        beta_raw = tl.load(beta_ptr + p * HV + hv).to(tl.float32)

        if USE_GATE:
            softplus = tl.log(1.0 + tl.exp(g_raw + dt_bias))
            g_log = -tl.exp(a_log) * softplus
        else:
            g_log = g_raw
        if USE_BETA_SIG:
            beta = 1.0 / (1.0 + tl.exp(-beta_raw))
            if ALLOW_NEG:
                beta = 2.0 * beta
        else:
            beta = beta_raw
        if L2NORM:
            q_ss = tl.sum(q * q, axis=0)
            k_ss = tl.sum(k * k, axis=0)
            q = q * tl.rsqrt(q_ss + 1.0e-6)
            k = k * tl.rsqrt(k_ss + 1.0e-6)
        q = q * SCALE
        decay = tl.exp(g_log)
        old_value = tl.sum(state * k[None, :], axis=1)
        value = beta * (v - decay * old_value)
        state = decay * state + value[:, None] * k[None, :]
        o = tl.sum(state * q[None, :], axis=1)
        tl.store(out_ptr + (p * HV + hv) * V + offs_v, o.to(out_ptr.dtype.element_ty), mask=vmask)

    if STATE_V_FIRST:
        out_off = ((r * HV + hv) * V + offs_v[:, None]) * K + offs_k[None, :]
    else:
        out_off = ((r * HV + hv) * K + offs_k[None, :]) * V + offs_v[:, None]
    tl.store(final_state_ptr + out_off, state, mask=vmask[:, None])


def gdn_fwd(
    q, k, v, g, beta,
    initial_state=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    A_log=None,
    dt_bias=None,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    state_v_first=False,
    use_gate_in_kernel=False,
    **kwargs,
):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    scale = (K ** -0.5) if scale is None else float(scale)
    if cu_seqlens is not None:
        if cu_seqlens_cpu is not None:
            bounds = [int(x) for x in cu_seqlens_cpu.detach().cpu().tolist()]
        else:
            bounds = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        num_seqs = len(bounds) - 1
        spans = list(zip(bounds[:-1], bounds[1:]))
    else:
        num_seqs = B
        spans = [(r * T, (r + 1) * T) for r in range(B)]
    out = torch.empty_like(v)
    fs_shape = (num_seqs, HV, V, K) if state_v_first else (num_seqs, HV, K, V)
    final_state = torch.empty(fs_shape, dtype=torch.float32, device=q.device)
    if num_seqs == 0 or (cu_seqlens is None and T == 0):
        return out, final_state
    BV = 128 if (T == 1 and V == 128 and cu_seqlens is None) else 64
    cu_arg = cu_seqlens if cu_seqlens is not None else cu_seqlens_cpu if cu_seqlens_cpu is not None else q
    a_arg = A_log if (use_gate_in_kernel and A_log is not None) else q
    d_arg = dt_bias if (use_gate_in_kernel and dt_bias is not None) else q
    init_arg = initial_state if initial_state is not None else q
    has_init = initial_state is not None
    seq_len = T if cu_seqlens is None else 0
    kernel = _gdn_recurrence_stateT_kernel if (cu_seqlens is not None or T > 1 or state_v_first) else _gdn_recurrence_kernel
    kernel[(num_seqs, HV, triton.cdiv(V, BV))](
        q, k, v, g, beta,
        init_arg, out, final_state,
        cu_arg, a_arg, d_arg,
        T_TOK=B * T,
        H=H, HV=HV, K=K, V=V, BV=BV,
        NUM_SEQS=num_seqs,
        START_PTR_KIND=0,
        HAS_INIT=has_init,
        IS_VARLEN=cu_seqlens is not None,
        USE_GATE=bool(use_gate_in_kernel),
        USE_BETA_SIG=bool(use_beta_sigmoid_in_kernel),
        ALLOW_NEG=bool(allow_neg_eigval),
        L2NORM=bool(use_qk_l2norm_in_kernel),
        STATE_V_FIRST=bool(state_v_first),
        SCALE=float(scale),
        SEQ_LEN=seq_len,
        num_warps=4,
    )
    return out, final_state


def golden_gdn(
    q, k, v, g, beta, initial_state=None, cu_seqlens=None,
    scale=None, use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False, state_v_first=False, use_gate_in_kernel=False,
    A_log=None, dt_bias=None,
):
    """Independent CPU PyTorch reference for GDNFwdOp (sequential recurrence)."""
    q0, k0, v0 = q.detach().cpu(), k.detach().cpu(), v.detach().cpu()
    g0, b0 = g.detach().cpu(), beta.detach().cpu()
    qf, kf, vf = q0.double(), k0.double(), v0.double()
    gf, bf = g0.double(), b0.double()
    dtype = q0.dtype
    B, T, H, K = qf.shape
    HV, V = vf.shape[2], vf.shape[3]
    scale = (K ** -0.5) if scale is None else float(scale)
    if use_gate_in_kernel:
        al = A_log.detach().cpu().double().view(1, 1, HV)
        db = dt_bias.detach().cpu().double().view(1, 1, HV)
        gf = -torch.exp(al) * torch.nn.functional.softplus(gf + db)
    if use_beta_sigmoid_in_kernel:
        bf = torch.sigmoid(bf.double()) * (2.0 if allow_neg_eigval else 1.0)
    if cu_seqlens is not None:
        bounds = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        spans = list(zip(bounds[:-1], bounds[1:]))
        num_seqs = len(spans)
    else:
        num_seqs = B
        spans = [(r * T, (r + 1) * T) for r in range(B)]
        qf = qf.reshape(B * T, H, K)
        kf = kf.reshape(B * T, H, K)
        vf = vf.reshape(B * T, HV, V)
        gf = gf.reshape(B * T, HV)
        bf = bf.reshape(B * T, HV)
    out = torch.zeros_like(v0)
    out_flat = out.reshape(B * T, HV, V)
    final = torch.zeros((num_seqs, HV, K, V), dtype=torch.float64)
    group = HV // H
    if initial_state is not None:
        st0 = initial_state.detach().cpu().double()
        if state_v_first:
            st0 = st0.transpose(-1, -2).contiguous()
    for r, (s, e) in enumerate(spans):
        for hv in range(HV):
            hk = hv // group
            state = st0[r, hv].clone() if initial_state is not None else torch.zeros(K, V, dtype=torch.float64)
            for p in range(s, e):
                qv = qf[p, hk].clone()
                kv = kf[p, hk].clone()
                vv = vf[p, hv]
                if use_qk_l2norm_in_kernel:
                    qv = qv * torch.rsqrt((qv * qv).sum() + 1e-6)
                    kv = kv * torch.rsqrt((kv * kv).sum() + 1e-6)
                qv = qv * scale
                decay = gf[p, hv].exp()
                old = state.T @ kv
                val = bf[p, hv] * (vv - decay * old)
                state = decay * state + kv[:, None] * val[None, :]
                out_flat[p, hv] = (qv @ state).to(dtype)
            final[r, hv] = state
    if state_v_first:
        final = final.transpose(-1, -2).contiguous()
    return out, final.float()


def _check_small(T=8, B=1, H=8, HV=8, K=128, V=128, dtype=torch.float16, seed=0, **flags):
    torch.manual_seed(seed)
    dev = torch.device("npu")
    q = (torch.randn(B, T, H, K) * 0.1).to(dtype)
    k = (torch.randn(B, T, H, K) * 0.1).to(dtype)
    v = (torch.randn(B, T, HV, V) * 0.1).to(dtype)
    g = (-torch.rand(B, T, HV)).to(dtype)
    beta = (torch.rand(B, T, HV) * 0.5).to(dtype)
    init = (torch.randn(B, HV, K, V) * 0.01).float() if flags.pop('has_init', False) else None
    A_log = dt_bias = None
    if flags.get('use_gate_in_kernel'):
        A_log = torch.rand(HV).float() * 2 + 0.1
        dt_bias = torch.rand(HV).float() * 0.05
        g = torch.randn(B, T, HV).to(dtype)
    if flags.get('use_beta_sigmoid_in_kernel'):
        beta = torch.randn(B, T, HV).to(dtype)
    if flags.get('state_v_first') and init is not None:
        init = init.transpose(-1, -2).contiguous()
    kw = dict(scale=None, **flags)
    out, fs = gdn_fwd(q.npu(), k.npu(), v.npu(), g.npu(), beta.npu(), initial_state=None if init is None else init.npu(),
                      A_log=None if A_log is None else A_log.npu(), dt_bias=None if dt_bias is None else dt_bias.npu(), **kw)
    ro, rf = golden_gdn(q, k, v, g, beta, initial_state=init, A_log=A_log, dt_bias=dt_bias, **kw)
    tol = 1.6e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(out.cpu().float(), ro.float(), atol=max(1e-3, tol), rtol=tol)
    torch.testing.assert_close(fs.cpu().float(), rf.float(), atol=max(1e-3, tol), rtol=tol)


def run_L0():
    _check_small(T=1, seed=1)
    _check_small(T=8, seed=2)


def run_L1():
    _check_small(T=1, seed=3, dtype=torch.bfloat16)
    _check_small(T=8, seed=4, dtype=torch.bfloat16)


def run_L2():
    _check_small(T=16, B=2, seed=5)


def run_boundary():
    _check_small(T=4, B=1, H=2, HV=4, K=64, V=64, seed=6, has_init=True)
    _check_small(T=1, B=2, H=2, HV=4, seed=7, use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, use_qk_l2norm_in_kernel=True)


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

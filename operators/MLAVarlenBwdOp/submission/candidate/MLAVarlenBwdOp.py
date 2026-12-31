"""OpenTileIR/Triton MLAVarlenBwdOp: packed MLA prefill backward."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _mla_bwd_delta_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_out_ptr,
    tile_qs_ptr, tile_qe_ptr, tile_q0_ptr, tile_kv0_ptr, tile_kve_ptr, tile_delta_ptr,
    T: tl.constexpr, H: tl.constexpr, DQK: tl.constexpr, DV: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, IS_CAUSAL: tl.constexpr, SCALE: tl.constexpr,
):
    pt = tl.program_id(0)
    h = tl.program_id(1)
    qs = tl.load(tile_qs_ptr + pt)
    qe = tl.load(tile_qe_ptr + pt)
    q0 = tl.load(tile_q0_ptr + pt)
    kv0 = tl.load(tile_kv0_ptr + pt)
    kve = tl.load(tile_kve_ptr + pt)
    delta_pos = tl.load(tile_delta_ptr + pt)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_qk = tl.arange(0, DQK)
    offs_v = tl.arange(0, DV)
    qpos = qs + offs_m
    qmask = qpos < qe
    q = tl.load(q_ptr + (qpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=qmask[:, None], other=0.0)
    do = tl.load(do_ptr + (qpos[:, None] * H + h) * DV + offs_v[None, :], mask=qmask[:, None], other=0.0)
    lse = tl.load(lse_ptr + h * T + qpos, mask=qmask, other=0.0).to(tl.float32)
    D = tl.zeros([BM], dtype=tl.float32)
    nkv = tl.cdiv(kve - kv0, BN)
    for it in tl.range(0, nkv):
        kb = kv0 + it * BN
        kpos = kb + offs_n
        kmask = kpos < kve
        k = tl.load(k_ptr + (kpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        vis = qmask[:, None] & kmask[None, :]
        if IS_CAUSAL:
            vis = vis & ((kpos[None, :] - kv0) <= (qpos[:, None] - q0) + delta_pos)
        lse_ok = lse > -1.0e37
        p = tl.where(vis & lse_ok[:, None], tl.exp(s - tl.where(lse_ok, lse, 0.0)[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        D += tl.sum(p * dp, axis=1)
    tl.store(delta_out_ptr + qpos * H + h, D, mask=qmask)


@triton.jit
def _mla_bwd_dq_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, o_ptr, lse_ptr, dq_ptr, d_out_ptr,
    tile_qs_ptr, tile_qe_ptr, tile_q0_ptr, tile_kv0_ptr, tile_kve_ptr, tile_delta_ptr,
    T: tl.constexpr, H: tl.constexpr, DQK: tl.constexpr, DV: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, IS_CAUSAL: tl.constexpr, SCALE: tl.constexpr,
):
    pt = tl.program_id(0)
    h = tl.program_id(1)
    qs = tl.load(tile_qs_ptr + pt)
    qe = tl.load(tile_qe_ptr + pt)
    q0 = tl.load(tile_q0_ptr + pt)
    kv0 = tl.load(tile_kv0_ptr + pt)
    kve = tl.load(tile_kve_ptr + pt)
    delta_pos = tl.load(tile_delta_ptr + pt)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_qk = tl.arange(0, DQK)
    offs_v = tl.arange(0, DV)
    qpos = qs + offs_m
    qmask = qpos < qe
    q = tl.load(q_ptr + (qpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=qmask[:, None], other=0.0)
    do = tl.load(do_ptr + (qpos[:, None] * H + h) * DV + offs_v[None, :], mask=qmask[:, None], other=0.0)
    lse = tl.load(lse_ptr + h * T + qpos, mask=qmask, other=0.0).to(tl.float32)
    o_q = tl.load(o_ptr + (qpos[:, None] * H + h) * DV + offs_v[None, :], mask=qmask[:, None], other=0.0).to(tl.float32)
    D = tl.sum(do.to(tl.float32) * o_q, axis=1)
    dq_acc = tl.zeros([BM, DQK], dtype=tl.float32)
    if IS_CAUSAL:
        q_end_tile = tl.minimum(qe, qs + BM)
        upper = tl.minimum(kve, q_end_tile + (kve - qe))
        nkv = tl.cdiv(tl.maximum(upper - kv0, 0), BN)
    else:
        nkv = tl.cdiv(kve - kv0, BN)
    for it in tl.range(0, nkv):
        kb = kv0 + it * BN
        kpos = kb + offs_n
        kmask = kpos < kve
        k = tl.load(k_ptr + (kpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        vis = qmask[:, None] & kmask[None, :]
        if IS_CAUSAL:
            vis = vis & ((kpos[None, :] - kv0) <= (qpos[:, None] - q0) + delta_pos)
        lse_ok = lse > -1.0e37
        p = tl.where(vis & lse_ok[:, None], tl.exp(s - tl.where(lse_ok, lse, 0.0)[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - D[:, None])
        dq_acc += tl.dot(ds.to(k_ptr.dtype.element_ty), k, out_dtype=tl.float32)
    dq = dq_acc * SCALE
    tl.store(d_out_ptr + h * T + qpos, D, mask=qmask)
    tl.store(dq_ptr + (qpos[:, None] * H + h) * DQK + offs_qk[None, :], dq.to(dq_ptr.dtype.element_ty), mask=qmask[:, None])


@triton.jit
def _mla_bwd_dkdv_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, d_in_ptr, lse_ptr, dk_ptr, dv_ptr,
    tile_ks_ptr, tile_ke_ptr, tile_q0_ptr, tile_qe_ptr, tile_kv0_ptr, tile_delta_ptr,
    T: tl.constexpr, H: tl.constexpr, DQK: tl.constexpr, DV: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, IS_CAUSAL: tl.constexpr, SCALE: tl.constexpr,
):
    pt = tl.program_id(0)
    h = tl.program_id(1)
    ks = tl.load(tile_ks_ptr + pt)
    ke = tl.load(tile_ke_ptr + pt)
    q0 = tl.load(tile_q0_ptr + pt)
    qe = tl.load(tile_qe_ptr + pt)
    kv0 = tl.load(tile_kv0_ptr + pt)
    delta_pos = tl.load(tile_delta_ptr + pt)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_qk = tl.arange(0, DQK)
    offs_v = tl.arange(0, DV)
    kpos = ks + offs_n
    kmask = kpos < ke
    k = tl.load(k_ptr + (kpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :], mask=kmask[:, None], other=0.0)
    dk_acc = tl.zeros([BN, DQK], dtype=tl.float32)
    dv_acc = tl.zeros([BN, DV], dtype=tl.float32)
    nq = tl.cdiv(qe - q0, BM)
    if IS_CAUSAL:
        min_q = ks - ke + qe
        start_it = tl.maximum(min_q - q0, 0) // BM
    else:
        start_it = 0
    for it in tl.range(start_it, nq):
        qb = q0 + it * BM
        qpos = qb + offs_m
        qmask = qpos < qe
        q = tl.load(q_ptr + (qpos[:, None] * H + h) * DQK + offs_qk[None, :], mask=qmask[:, None], other=0.0)
        do = tl.load(do_ptr + (qpos[:, None] * H + h) * DV + offs_v[None, :], mask=qmask[:, None], other=0.0)
        lse = tl.load(lse_ptr + h * T + qpos, mask=qmask, other=0.0).to(tl.float32)
        D = tl.load(d_in_ptr + h * T + qpos, mask=qmask, other=0.0).to(tl.float32)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        vis = qmask[:, None] & kmask[None, :]
        if IS_CAUSAL:
            vis = vis & ((kpos[None, :] - kv0) <= (qpos[:, None] - q0) + delta_pos)
        lse_ok = lse > -1.0e37
        p = tl.where(vis & lse_ok[:, None], tl.exp(s - tl.where(lse_ok, lse, 0.0)[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - D[:, None])
        dt = k_ptr.dtype.element_ty
        dk_acc += tl.dot(tl.trans(ds.to(dt)), q, out_dtype=tl.float32)
        dv_acc += tl.dot(tl.trans(p.to(dt)), do, out_dtype=tl.float32)
    dk = dk_acc * SCALE
    tl.store(dk_ptr + (kpos[:, None] * H + h) * DQK + offs_qk[None, :], dk.to(dk_ptr.dtype.element_ty), mask=kmask[:, None])
    tl.store(dv_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :], dv_acc.to(dv_ptr.dtype.element_ty), mask=kmask[:, None])


def _build_tiles(cu_q, cu_kv, BM, BN):
    q_tiles, kv_tiles = [], []
    for r in range(len(cu_q) - 1):
        q0, q1 = int(cu_q[r]), int(cu_q[r + 1])
        k0, k1 = int(cu_kv[r]), int(cu_kv[r + 1])
        delta = (k1 - k0) - (q1 - q0)
        for qs in range(q0, q1, BM):
            q_tiles.append((qs, q1, q0, k0, k1, delta))
        for ks in range(k0, k1, BN):
            kv_tiles.append((ks, k1, q0, q1, k0, delta))
    return q_tiles, kv_tiles


def mla_varlen_bwd(
    do,
    q,
    k,
    v,
    o,
    lse,
    cu_seqlens_q,
    cu_seqlens_kv,
    is_causal=True,
    sm_scale=None,
    validate_inputs=False,
    **kwargs,
):
    do = do.contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    lse = lse.contiguous()
    cu_q = cu_seqlens_q.detach().cpu().tolist()
    cu_kv = cu_seqlens_kv.detach().cpu().tolist()
    T, H, DQK = q.shape
    DV = v.shape[-1]
    scale = (DQK ** -0.5) if sm_scale is None else float(sm_scale)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if T == 0:
        return dq, dk, dv
    d_buf = torch.empty((H, T), dtype=torch.float32, device=q.device)
    BM, BN = 64, 128
    qt, kt = _build_tiles(cu_q, cu_kv, BM, BN)
    dev = q.device
    def t4(lst):
        return torch.tensor(lst, dtype=torch.int32, device=dev)
    if qt:
        q_t = list(zip(*qt))
        t_qs, t_qe, t_q0, t_kv0, t_kve, t_delta = (t4(x) for x in q_t)
        _mla_bwd_dq_kernel[(len(qt), H)](
            q, k, v, do, o, lse, dq, d_buf,
            t_qs, t_qe, t_q0, t_kv0, t_kve, t_delta,
            T=T, H=H, DQK=DQK, DV=DV, BM=BM, BN=BN,
            IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
        )
    if kt:
        # (ks, ke, q0, qe, kv0, delta)
        k_t = list(zip(*kt))
        t_ks, t_ke, t_q0, t_qe, t_kv0, t_delta = (t4(x) for x in k_t)
        _mla_bwd_dkdv_kernel[(len(kt), H)](
            q, k, v, do, d_buf, lse, dk, dv,
            t_ks, t_ke, t_q0, t_qe, t_kv0, t_delta,
            T=T, H=H, DQK=DQK, DV=DV, BM=BM, BN=BN,
            IS_CAUSAL=bool(is_causal), SCALE=float(scale), num_warps=4,
        )
    return dq, dk, dv


def golden_mla_varlen_bwd(
    do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv,
    is_causal=True, sm_scale=None,
):
    """Independent CPU PyTorch reference for MLAVarlenBwdOp."""
    do = do.detach().cpu().float()
    q = q.detach().cpu()
    k = k.detach().cpu()
    v = v.detach().cpu()
    cu_q = cu_seqlens_q.detach().cpu().tolist()
    cu_kv = cu_seqlens_kv.detach().cpu().tolist()
    T, H, DQK = q.shape
    scale = (DQK ** -0.5) if sm_scale is None else float(sm_scale)
    dq = torch.zeros((T, H, DQK), dtype=torch.float32)
    dk = torch.zeros((T, H, DQK), dtype=torch.float32)
    dv = torch.zeros((T, H, v.shape[-1]), dtype=torch.float32)
    for r in range(len(cu_q) - 1):
        q0, q1 = int(cu_q[r]), int(cu_q[r + 1])
        k0, k1 = int(cu_kv[r]), int(cu_kv[r + 1])
        q_len, kv_len = q1 - q0, k1 - k0
        delta = kv_len - q_len
        key = k[k0:k1].float()
        val = v[k0:k1].float()
        qpos = torch.arange(q_len) + delta
        kpos = torch.arange(kv_len)
        for h in range(H):
            sc = (q[q0:q1, h].float() @ key[:, h].T) * scale
            if is_causal:
                sc = sc.masked_fill(kpos[None, :] > qpos[:, None], -float("inf"))
            lse_h = sc.logsumexp(-1, keepdim=True)
            p = torch.exp(sc - lse_h).nan_to_num(0.0)
            go = do[q0:q1, h].float()
            dp = go @ val[:, h].T
            ds = p * (dp - (p * dp).sum(-1, keepdim=True))
            dv[k0:k1, h] += p.T @ go
            dk[k0:k1, h] += ds.T @ q[q0:q1, h].float()
            dq[q0:q1, h] = ds @ key[:, h]
    return (dq * scale).to(q.dtype), (dk * scale).to(q.dtype), dv.to(q.dtype)


def _check_small(T=32, H=2, DQK=192, DV=128, dtype=torch.float16, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("npu")
    lens = [T // 2, T - T // 2]
    cu_q = torch.tensor([0, lens[0], T], dtype=torch.int32)
    cu_kv = cu_q.clone()
    q = torch.randn(T, H, DQK, dtype=torch.float32).to(dtype)
    k = torch.randn(T, H, DQK, dtype=torch.float32).to(dtype)
    v = torch.randn(T, H, DV, dtype=torch.float32).to(dtype)
    do = torch.randn(T, H, DV, dtype=torch.float32).to(dtype)
    lse = torch.empty(H, T, dtype=torch.float32)
    o = torch.empty(T, H, DV, dtype=torch.float32)
    # compute lse and o matching reference forward
    for r in range(2):
        q0, q1 = int(cu_q[r]), int(cu_q[r + 1])
        n = q1 - q0
        rows = torch.arange(n)
        for h in range(H):
            sc = (q[q0:q1, h].float() @ k[q0:q1, h].float().T) / (DQK ** 0.5)
            sc = sc.masked_fill(rows[:, None] < rows[None, :], -float("inf"))
            ls = sc.logsumexp(-1)
            lse[h, q0:q1] = ls
            o[q0:q1, h] = torch.exp(sc - ls[:, None]) @ v[q0:q1, h].float()
    o = o.to(dtype)
    got = mla_varlen_bwd(do.npu(), q.npu(), k.npu(), v.npu(), o.npu(), lse.npu(), cu_q.npu(), cu_kv.npu())
    ref = golden_mla_varlen_bwd(do, q, k, v, o, lse, cu_q, cu_kv)
    tol = 1.6e-2 if dtype == torch.bfloat16 else 1e-3
    for g, r in zip(got, ref):
        torch.testing.assert_close(g.cpu().float(), r.float(), atol=max(5e-3, tol), rtol=tol)


def run_L0():
    _check_small(seed=1)


def run_L1():
    _check_small(dtype=torch.bfloat16, seed=2)


def run_L2():
    _check_small(seed=3)


def run_boundary():
    _check_small(T=17, H=1, seed=4)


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

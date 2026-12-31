"""OpenTileIR/Triton MLAVarlenFwdOp: packed MLA prefill with FP32 LSE output."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _mla_varlen_fwd_kernel(
    q_ptr,
    knope_ptr,
    kpe_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    tile_qstart_ptr,
    tile_seqend_ptr,
    tile_kvstart_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    DN: tl.constexpr,
    DPE: tl.constexpr,
    DV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    h = tl.program_id(1)
    qs = tl.load(tile_qstart_ptr + pid_tile)
    se = tl.load(tile_seqend_ptr + pid_tile)
    ks = tl.load(tile_kvstart_ptr + pid_tile)
    key_end = tl.minimum(se, qs + BM) if IS_CAUSAL else se
    if qs < se:
        offs_m = tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_nope = tl.arange(0, DN)
        offs_pe = tl.arange(0, DPE)
        offs_v = tl.arange(0, DV)
        qpos = qs + offs_m
        qmask = qpos < se

        q_nope = tl.load(
            q_ptr
            + (qpos[:, None] * H + h) * (DN + DPE)
            + offs_nope[None, :],
            mask=qmask[:, None],
            other=0.0,
        )
        q_pe = tl.load(
            q_ptr
            + (qpos[:, None] * H + h) * (DN + DPE)
            + DN
            + offs_pe[None, :],
            mask=qmask[:, None],
            other=0.0,
        )

        m_i = tl.full([BM], -1.0e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, DV], dtype=tl.float32)
        n_kv = tl.cdiv(key_end - ks, BN)
        if IS_CAUSAL:
            n_full = (qs - ks) // BN
            for it in tl.range(0, n_full):
                kb = ks + it * BN
                kpos = kb + offs_n
                k_nope = tl.load(
                    knope_ptr + (kpos[:, None] * H + h) * DN + offs_nope[None, :]
                )
                k_pe = tl.load(kpe_ptr + kpos[:, None] * DPE + offs_pe[None, :])
                v_tile = tl.load(
                    v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :]
                )
                scores = tl.dot(q_nope, tl.trans(k_nope), out_dtype=tl.float32)
                scores += tl.dot(q_pe, tl.trans(k_pe), out_dtype=tl.float32)
                scores = scores * SCALE
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = alpha * l_i + tl.sum(p, axis=1)
                p_cast = p.to(q_ptr.dtype.element_ty)
                acc = alpha[:, None] * acc + tl.dot(p_cast, v_tile, out_dtype=tl.float32)
                m_i = m_new
            for it in tl.range(n_full, n_kv):
                kb = ks + it * BN
                kpos = kb + offs_n
                kmask = kpos < key_end
                k_nope = tl.load(
                    knope_ptr + (kpos[:, None] * H + h) * DN + offs_nope[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                k_pe = tl.load(
                    kpe_ptr + kpos[:, None] * DPE + offs_pe[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                v_tile = tl.load(
                    v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                scores = tl.dot(q_nope, tl.trans(k_nope), out_dtype=tl.float32)
                scores += tl.dot(q_pe, tl.trans(k_pe), out_dtype=tl.float32)
                scores = scores * SCALE
                visible = qmask[:, None] & kmask[None, :] & (kpos[None, :] <= qpos[:, None])
                scores = tl.where(visible, scores, -1.0e38)
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = alpha * l_i + tl.sum(p, axis=1)
                p_cast = p.to(q_ptr.dtype.element_ty)
                acc = alpha[:, None] * acc + tl.dot(p_cast, v_tile, out_dtype=tl.float32)
                m_i = m_new
        else:
            for it in tl.range(0, n_kv):
                kb = ks + it * BN
                kpos = kb + offs_n
                kmask = kpos < key_end
                k_nope = tl.load(
                    knope_ptr + (kpos[:, None] * H + h) * DN + offs_nope[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                k_pe = tl.load(
                    kpe_ptr + kpos[:, None] * DPE + offs_pe[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                v_tile = tl.load(
                    v_ptr + (kpos[:, None] * H + h) * DV + offs_v[None, :],
                    mask=kmask[:, None], other=0.0,
                )
                scores = tl.dot(q_nope, tl.trans(k_nope), out_dtype=tl.float32)
                scores += tl.dot(q_pe, tl.trans(k_pe), out_dtype=tl.float32)
                scores = scores * SCALE
                visible = qmask[:, None] & kmask[None, :]
                scores = tl.where(visible, scores, -1.0e38)
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = alpha * l_i + tl.sum(p, axis=1)
                p_cast = p.to(q_ptr.dtype.element_ty)
                acc = alpha[:, None] * acc + tl.dot(p_cast, v_tile, out_dtype=tl.float32)
                m_i = m_new

        lse = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        out = acc / tl.maximum(l_i[:, None], 1.0e-30)
        tl.store(
            o_ptr + (qpos[:, None] * H + h) * DV + offs_v[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=qmask[:, None],
        )
        tl.store(lse_ptr + qpos * H + h, lse, mask=qmask)


def mla_varlen(
    q,
    k_nope,
    k_pe,
    v,
    cu_seqlens,
    is_causal=True,
    sm_scale=None,
    dim_v=None,
):
    q = q.contiguous()
    k_nope = k_nope.contiguous()
    k_pe = k_pe.contiguous()
    v = v.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    T, H, DQK = q.shape
    DN = k_nope.shape[-1]
    DPE = k_pe.shape[-1]
    DV = v.shape[-1]
    scale = (DQK ** -0.5) if sm_scale is None else float(sm_scale)
    o = torch.empty((T, H, DV), dtype=q.dtype, device=q.device)
    lse = torch.empty((T, H), dtype=torch.float32, device=q.device)
    if T == 0:
        return o, lse
    cu = cu_seqlens.detach().cpu().tolist()
    BM = 128
    qstarts, seqends, kvstarts = [], [], []
    for r in range(len(cu) - 1):
        bos, eos = int(cu[r]), int(cu[r + 1])
        n = eos - bos
        for b0 in range(0, n, BM):
            qstarts.append(bos + b0)
            seqends.append(eos)
            kvstarts.append(bos)
    ntiles = len(qstarts)
    if ntiles == 0:
        return o, lse
    dev = q.device
    t_qstart = torch.tensor(qstarts, dtype=torch.int32, device=dev)
    t_seqend = torch.tensor(seqends, dtype=torch.int32, device=dev)
    t_kvstart = torch.tensor(kvstarts, dtype=torch.int32, device=dev)
    _mla_varlen_fwd_kernel[(ntiles, H)](
        q,
        k_nope,
        k_pe,
        v,
        o,
        lse,
        t_qstart,
        t_seqend,
        t_kvstart,
        T=T,
        H=H,
        DN=DN,
        DPE=DPE,
        DV=DV,
        BM=BM,
        BN=128,
        IS_CAUSAL=bool(is_causal),
        SCALE=float(scale),
        num_warps=4,
    )
    return o, lse


def golden_mla_varlen(
    q,
    k_nope,
    k_pe,
    v,
    cu_seqlens,
    is_causal=True,
    sm_scale=None,
):
    """Independent CPU PyTorch reference for MLAVarlenFwdOp."""
    q = q.detach().cpu()
    kn = k_nope.detach().cpu()
    kp = k_pe.detach().cpu()
    val = v.detach().cpu()
    cu = cu_seqlens.detach().cpu().tolist()
    T, H, DQK = q.shape
    DV = val.shape[-1]
    scale = (DQK ** -0.5) if sm_scale is None else float(sm_scale)
    o = torch.empty((T, H, DV), dtype=q.dtype)
    lse = torch.empty((T, H), dtype=torch.float32)
    for r in range(len(cu) - 1):
        bos, eos = int(cu[r]), int(cu[r + 1])
        n = eos - bos
        key = torch.cat(
            [kn[bos:eos].float(), kp[bos:eos, None].expand(-1, H, -1).float()], dim=-1
        )
        vv = val[bos:eos].float()
        rows = torch.arange(n)
        for h in range(H):
            scores = (q[bos:eos, h].float() @ key[:, h].T) * scale
            if is_causal:
                scores = scores.masked_fill(rows[:, None] < rows[None, :], -float("inf"))
            ls = scores.logsumexp(-1)
            p = (scores - ls[:, None]).exp()
            o[bos:eos, h] = (p @ vv[:, h]).to(q.dtype)
            lse[bos:eos, h] = ls
    return o, lse


def _check_small(T=32, H=4, DN=128, DPE=64, DV=128, dtype=torch.float16, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("npu")
    lens = [T // 2, T - T // 2]
    cu = torch.tensor([0, lens[0], T], dtype=torch.int32)
    q = torch.randn(T, H, DN + DPE, dtype=torch.float32).to(dtype)
    kn = torch.randn(T, H, DN, dtype=torch.float32).to(dtype)
    kp = torch.randn(T, DPE, dtype=torch.float32).to(dtype)
    v = torch.randn(T, H, DV, dtype=torch.float32).to(dtype)
    o, lse = mla_varlen(q.npu(), kn.npu(), kp.npu(), v.npu(), cu.npu())
    ro, rl = golden_mla_varlen(q, kn, kp, v, cu)
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(o.cpu().float(), ro.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(lse.cpu().float(), rl.float(), atol=2e-3, rtol=2e-3)


def run_L0():
    _check_small(seed=1)


def run_L1():
    _check_small(dtype=torch.bfloat16, seed=2)


def run_L2():
    _check_small(seed=3)


def run_boundary():
    _check_small(T=17, H=2, seed=4)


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

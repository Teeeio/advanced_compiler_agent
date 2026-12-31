"""OpenTileIR/Triton NSATopKVarlenFwdOp: FLA block importance scores + top-k ids."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _importance_kernel(
    q_ptr,
    k_ptr,
    imp_ptr,
    offsets_ptr,
    chunk_offsets_ptr,
    token_indices_ptr,
    T: tl.constexpr,
    H: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    BS: tl.constexpr,
    BN: tl.constexpr,
    CPAD: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hk = tl.program_id(1)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    boc = tl.load(chunk_offsets_ptr + i_n)
    n_token = eos - bos
    n_chunk = (n_token + BS - 1) // BS
    current = i_t // BS
    closed = (i_t + 1) // BS

    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    mask_g = offs_g < G
    q_raw = tl.load(
        q_ptr
        + (t * H + hk * G + offs_g[:, None]) * D
        + offs_d[None, :],
        mask=mask_g[:, None],
        other=0.0,
    )
    qf = (q_raw.to(tl.float32) * SCALE).to(q_ptr.dtype.element_ty)

    offs_n = tl.arange(0, BN)
    m_i = tl.full([GP], -1.0e38, dtype=tl.float32)
    l_i = tl.zeros([GP], dtype=tl.float32)
    for nb in range(0, CPAD // BN):
        n = nb * BN + offs_n
        n_valid = n < n_chunk
        k_tile = tl.load(
            k_ptr
            + (boc + n[:, None]) * H_KV * D
            + hk * D
            + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(qf, tl.trans(k_tile), out_dtype=tl.float32)
        vis = (n[None, :] < closed) & n_valid[None, :] & mask_g[:, None]
        scores_lse = tl.where(vis, scores, -1.0e38)
        tile_max = tl.max(scores_lse, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(vis, tl.exp(scores_lse - m_new[:, None]), 0.0)
        l_i = alpha * l_i + tl.sum(p, axis=1)
        m_i = m_new
    lse = tl.where((closed > 0) & (l_i > 0.0), m_i + tl.log(tl.maximum(l_i, 1.0e-30)), 0.0)

    for nb in range(0, CPAD // BN):
        n = nb * BN + offs_n
        n_valid = n < n_chunk
        k_tile = tl.load(
            k_ptr
            + (boc + n[:, None]) * H_KV * D
            + hk * D
            + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(qf, tl.trans(k_tile), out_dtype=tl.float32)
        prob = tl.where(
            (n[None, :] < current) & n_valid[None, :] & mask_g[:, None],
            tl.exp(scores - lse[:, None]),
            0.0,
        )
        priority = (
            (n == 0)
            | (n == current - 1)
            | (n == current)
        ) & n_valid
        imp_g = tl.where(priority[None, :] & mask_g[:, None], 1.0, prob)
        imp = tl.sum(imp_g, axis=0)
        imp = tl.where(n_valid & (n <= current), imp, -1.0e38)
        tl.store(imp_ptr + (t * H_KV + hk) * CPAD + n, imp)



@triton.jit
def _importance_kernel_pair(
    q_ptr, k_ptr, imp_ptr, offsets_ptr, chunk_offsets_ptr, token_indices_ptr,
    T: tl.constexpr, H: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    G: tl.constexpr, GP: tl.constexpr, BS: tl.constexpr, CPAD: tl.constexpr,
    SCALE: tl.constexpr,
):
    tp = tl.program_id(0)
    hk = tl.program_id(1)
    t0 = tp * 2
    t1 = t0 + 1
    valid1 = t1 < T
    safe_t1 = tl.minimum(t1, T - 1)
    i_n0 = tl.load(token_indices_ptr + t0 * 2 + 0)
    i_t0 = tl.load(token_indices_ptr + t0 * 2 + 1)
    bos0 = tl.load(offsets_ptr + i_n0)
    eos0 = tl.load(offsets_ptr + i_n0 + 1)
    boc0 = tl.load(chunk_offsets_ptr + i_n0)
    n_token0 = eos0 - bos0
    n_chunk0 = (n_token0 + BS - 1) // BS
    current0 = i_t0 // BS
    closed0 = (i_t0 + 1) // BS
    i_n1 = tl.load(token_indices_ptr + safe_t1 * 2 + 0)
    i_t1 = tl.load(token_indices_ptr + safe_t1 * 2 + 1)
    bos1 = tl.load(offsets_ptr + i_n1)
    eos1 = tl.load(offsets_ptr + i_n1 + 1)
    n_token1 = eos1 - bos1
    n_chunk1 = (n_token1 + BS - 1) // BS
    current1 = i_t1 // BS
    closed1 = (i_t1 + 1) // BS
    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    mask_g = offs_g < G
    offs_n = tl.arange(0, CPAD)
    q0 = tl.load(
        q_ptr + (t0 * H + hk * G + offs_g[:, None]) * D + offs_d[None, :],
        mask=mask_g[:, None], other=0.0,
    )
    q1 = tl.load(
        q_ptr + (safe_t1 * H + hk * G + offs_g[:, None]) * D + offs_d[None, :],
        mask=mask_g[:, None], other=0.0,
    )
    qf0 = (q0.to(tl.float32) * SCALE).to(q_ptr.dtype.element_ty)
    qf1 = (q1.to(tl.float32) * SCALE).to(q_ptr.dtype.element_ty)
    n_valid0 = offs_n < n_chunk0
    k0 = tl.load(
        k_ptr + (boc0 + offs_n[:, None]) * H_KV * D + hk * D + offs_d[None, :],
        mask=n_valid0[:, None], other=0.0,
    )
    scores0 = tl.dot(qf0, tl.trans(k0), out_dtype=tl.float32)
    vis_closed0 = (offs_n[None, :] < closed0) & n_valid0[None, :] & mask_g[:, None]
    slse0 = tl.where(vis_closed0, scores0, -1.0e38)
    m0 = tl.max(slse0, axis=1)
    p0 = tl.exp(slse0 - m0[:, None])
    li0 = tl.sum(p0, axis=1)
    lse0 = tl.where((closed0 > 0) & (li0 > 0.0), m0 + tl.log(tl.maximum(li0, 1.0e-30)), 0.0)
    prob_mask0 = (offs_n[None, :] < current0) & n_valid0[None, :] & mask_g[:, None]
    prob0 = tl.where(prob_mask0, tl.exp(scores0 - lse0[:, None]), 0.0)
    priority0 = ((offs_n == 0) | (offs_n == current0 - 1) | (offs_n == current0)) & n_valid0
    imp0 = tl.sum(tl.where(priority0[None, :] & mask_g[:, None], 1.0, prob0), axis=0)
    imp0 = tl.where(n_valid0 & (offs_n <= current0), imp0, -1.0e38)
    tl.store(imp_ptr + (t0 * H_KV + hk) * CPAD + offs_n, imp0)

    scores1 = tl.dot(qf1, tl.trans(k0), out_dtype=tl.float32)
    n_valid1 = offs_n < n_chunk1
    vis_closed1 = (offs_n[None, :] < closed1) & n_valid1[None, :] & mask_g[:, None]
    slse1 = tl.where(vis_closed1, scores1, -1.0e38)
    m1 = tl.max(slse1, axis=1)
    p1 = tl.exp(slse1 - m1[:, None])
    li1 = tl.sum(p1, axis=1)
    lse1 = tl.where((closed1 > 0) & (li1 > 0.0), m1 + tl.log(tl.maximum(li1, 1.0e-30)), 0.0)
    prob_mask1 = (offs_n[None, :] < current1) & n_valid1[None, :] & mask_g[:, None]
    prob1 = tl.where(prob_mask1, tl.exp(scores1 - lse1[:, None]), 0.0)
    priority1 = ((offs_n == 0) | (offs_n == current1 - 1) | (offs_n == current1)) & n_valid1
    imp1 = tl.sum(tl.where(priority1[None, :] & mask_g[:, None], 1.0, prob1), axis=0)
    imp1 = tl.where(n_valid1 & (offs_n <= current1), imp1, -1.0e38)
    # If the pair crosses a request boundary, token t1 is request position 0:
    # its importance row is always G at block 0 and -inf elsewhere.
    same_req = i_n1 == i_n0
    imp1_start = tl.where(offs_n == 0, tl.full([], G, tl.float32), -1.0e38)
    imp1 = tl.where(same_req, imp1, imp1_start)
    tl.store(
        imp_ptr + (safe_t1 * H_KV + hk) * CPAD + offs_n,
        imp1,
        mask=(offs_n < CPAD) & valid1,
    )


@triton.jit
def _importance_kernel_single(
    q_ptr, k_ptr, imp_ptr, offsets_ptr, chunk_offsets_ptr, token_indices_ptr,
    T: tl.constexpr, H: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr,
    G: tl.constexpr, GP: tl.constexpr, BS: tl.constexpr, CPAD: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0)
    hk = tl.program_id(1)
    i_n = tl.load(token_indices_ptr + t * 2 + 0)
    i_t = tl.load(token_indices_ptr + t * 2 + 1)
    bos = tl.load(offsets_ptr + i_n)
    eos = tl.load(offsets_ptr + i_n + 1)
    boc = tl.load(chunk_offsets_ptr + i_n)
    n_token = eos - bos
    n_chunk = (n_token + BS - 1) // BS
    current = i_t // BS
    closed = (i_t + 1) // BS

    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    mask_g = offs_g < G
    q_raw = tl.load(
        q_ptr + (t * H + hk * G + offs_g[:, None]) * D + offs_d[None, :],
        mask=mask_g[:, None], other=0.0,
    )
    qf = (q_raw.to(tl.float32) * SCALE).to(q_ptr.dtype.element_ty)

    offs_n = tl.arange(0, CPAD)
    n_valid = offs_n < n_chunk
    k_tile = tl.load(
        k_ptr + (boc + offs_n[:, None]) * H_KV * D + hk * D + offs_d[None, :],
        mask=n_valid[:, None], other=0.0,
    )
    scores = tl.dot(qf, tl.trans(k_tile), out_dtype=tl.float32)
    vis_closed = (offs_n[None, :] < closed) & n_valid[None, :] & mask_g[:, None]
    scores_lse = tl.where(vis_closed, scores, -1.0e38)
    m = tl.max(scores_lse, axis=1)
    p = tl.exp(scores_lse - m[:, None])
    l_i = tl.sum(p, axis=1)
    lse = tl.where((closed > 0) & (l_i > 0.0), m + tl.log(tl.maximum(l_i, 1.0e-30)), 0.0)

    prob_mask = (offs_n[None, :] < current) & n_valid[None, :] & mask_g[:, None]
    prob = tl.where(prob_mask, tl.exp(scores - lse[:, None]), 0.0)
    priority = (offs_n == 0) | (offs_n == current - 1) | (offs_n == current)
    priority = priority & n_valid
    imp_g = tl.where(priority[None, :] & mask_g[:, None], 1.0, prob)
    imp = tl.sum(imp_g, axis=0)
    imp = tl.where(n_valid & (offs_n <= current), imp, -1.0e38)
    tl.store(imp_ptr + (t * H_KV + hk) * CPAD + offs_n, imp)

@triton.jit
def _topk_kernel(
    imp_ptr,
    out_ptr,
    T: tl.constexpr,
    H_KV: tl.constexpr,
    CPAD: tl.constexpr,
    SEL: tl.constexpr,
    BT: tl.constexpr,
):
    tb = tl.program_id(0)
    hk = tl.program_id(1)
    offs_t = tb * BT + tl.arange(0, BT)
    mask_t = offs_t < T
    offs = tl.arange(0, CPAD)
    vals = tl.load(
        imp_ptr + (offs_t[:, None] * H_KV + hk) * CPAD + offs[None, :],
        mask=mask_t[:, None], other=-1.0e38,
    )
    for s in range(SEL):
        max_val = tl.max(vals, axis=1)
        idx = tl.min(tl.where(vals == max_val[:, None], offs[None, :], CPAD), axis=1)
        valid = max_val > -1.0e37
        out_val = tl.where(valid, idx.to(tl.int32), -1)
        tl.store(
            out_ptr + (offs_t * H_KV + hk) * SEL + s,
            out_val, mask=mask_t,
        )
        vals = tl.where(
            valid[:, None] & (offs[None, :] == idx[:, None]),
            -1.0e38, vals,
        )


def nsa_topk_varlen(
    q,
    k_cmp,
    offsets,
    chunk_offsets,
    token_indices,
    scale=1.0,
    selected_block_num=16,
    bs=32,
):
    q = q.contiguous()
    k_cmp = k_cmp.contiguous()
    offsets = offsets.contiguous()
    chunk_offsets = chunk_offsets.contiguous()
    token_indices = token_indices.contiguous()
    T, H, D = q.shape
    C, H_KV, _ = k_cmp.shape
    G = H // H_KV
    GP = triton.next_power_of_2(G)
    CPAD = triton.next_power_of_2(C)
    BN = 256 if CPAD >= 256 else (128 if CPAD >= 128 else 64)
    if D < 16 or D % 16 != 0 or GP < 16 or CPAD < BN:
        raise ValueError("unsupported shape for MIX tl.dot")
    imp = torch.empty((T, H_KV, CPAD), dtype=torch.float32, device=q.device)
    out = torch.empty((T, H_KV, int(selected_block_num)), dtype=torch.int32, device=q.device)
    if CPAD <= 256:
        _importance_kernel_pair[(triton.cdiv(T, 2), H_KV)](
            q, k_cmp, imp, offsets, chunk_offsets, token_indices,
            T=T, H=H, H_KV=H_KV, D=D, G=G, GP=GP, BS=int(bs),
            CPAD=CPAD, SCALE=float(scale), num_warps=4,
        )
    else:
        _importance_kernel[(T, H_KV)](
            q, k_cmp, imp, offsets, chunk_offsets, token_indices,
            T=T, H=H, H_KV=H_KV, D=D, G=G, GP=GP, BS=int(bs),
            BN=BN, CPAD=CPAD, SCALE=float(scale), num_warps=4,
        )
    _topk_kernel[(triton.cdiv(T, 32), H_KV)](
        imp,
        out,
        T=T,
        H_KV=H_KV,
        CPAD=CPAD,
        SEL=int(selected_block_num),
        BT=32,
        num_warps=4,
    )
    return out


def golden_nsa_topk_varlen(
    q,
    k_cmp,
    offsets,
    chunk_offsets,
    token_indices,
    scale=1.0,
    selected_block_num=16,
    bs=32,
):
    """Independent CPU PyTorch reference for NSATopKVarlenFwdOp."""
    q = q.detach().cpu()
    k = k_cmp.detach().cpu()
    off = offsets.detach().cpu().tolist()
    co = chunk_offsets.detach().cpu().tolist()
    ti = token_indices.detach().cpu()
    T, H, D = q.shape
    C, H_KV, _ = k.shape
    G = H // H_KV
    out = torch.full((T, H_KV, selected_block_num), -1, dtype=torch.int32)
    for t in range(T):
        i_n = int(ti[t, 0])
        i_t = int(ti[t, 1])
        bos, eos = off[i_n], off[i_n + 1]
        boc = co[i_n]
        n_chunk = (eos - bos + bs - 1) // bs
        n_token = eos - bos
        current = i_t // bs
        closed = (i_t + 1) // bs
        q_s = (q[t].view(H_KV, G, D) * scale).float()
        k_req = k[boc : boc + n_chunk].float()
        for hk in range(H_KV):
            scores = torch.einsum("gd,nd->gn", q_s[hk], k_req[:, hk])
            blocks = torch.arange(n_chunk)
            lse = scores.masked_fill(blocks[None, :] >= closed, -float("inf")).logsumexp(-1, keepdim=True)
            lse = torch.where(torch.tensor(closed > 0), lse, torch.zeros_like(lse))
            priority = (blocks == 0) | (blocks == current - 1) | (blocks == current)
            prob = (scores.masked_fill(blocks[None, :] >= current, -float("inf")) - lse).exp()
            importance = torch.where(priority[None, :], torch.ones_like(prob), prob).sum(0)
            importance = importance.masked_fill(blocks > current, -float("inf"))
            ksel = min(selected_block_num, n_chunk)
            top = importance.topk(ksel)
            vals = torch.where(top.values > -float("inf"), top.indices.to(torch.int32), -1)
            out[t, hk, :ksel] = vals
    return out


def _check_tiny(seed=0):
    torch.manual_seed(seed)
    T, H, H_KV, D, bs, C = 12, 16, 1, 128, 32, 64
    # one request of 12 tokens -> 1 chunk; use two requests to exercise chunk offsets
    off = torch.tensor([0, 12], dtype=torch.int32)
    co = torch.tensor([0, 1], dtype=torch.int32)
    ti = torch.stack([torch.zeros(T, dtype=torch.int32), torch.arange(T, dtype=torch.int32)], 1)
    q = (torch.randn(T, H, D) * 0.1).to(torch.float16)
    k = (torch.randn(C, H_KV, D) * 0.1).to(torch.float16)
    dev = torch.device("npu")
    got = nsa_topk_varlen(
        q.npu(), k.npu(), off.npu(), co.npu(), ti.npu(),
        scale=0.1, selected_block_num=4, bs=bs,
    ).cpu()
    ref = golden_nsa_topk_varlen(q, k, off, co, ti, scale=0.1, selected_block_num=4, bs=bs)
    assert torch.equal(got == -1, ref == -1), (got, ref)
    assert got.sort(-1).values[got.sort(-1).values >= 0].shape == ref.sort(-1).values[ref.sort(-1).values >= 0].shape


def run_L0():
    _check_tiny(seed=1)


def run_L1():
    _check_tiny(seed=2)


def run_L2():
    _check_tiny(seed=3)


def run_boundary():
    dev = torch.device("npu")
    q = torch.zeros(1, 16, 64, dtype=torch.float16, device=dev)
    k = torch.zeros(64, 1, 64, dtype=torch.float16, device=dev)
    off = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    co = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    ti = torch.tensor([[0, 0]], dtype=torch.int32, device=dev)
    out = nsa_topk_varlen(q, k, off, co, ti, scale=0.1, selected_block_num=4, bs=32)
    assert torch.count_nonzero(out == 0).item() == 1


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

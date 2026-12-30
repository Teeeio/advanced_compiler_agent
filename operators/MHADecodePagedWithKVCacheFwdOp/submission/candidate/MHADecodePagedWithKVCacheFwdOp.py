"""OpenTileIR/Triton MHADecodePagedWithKVCacheFwdOp paged decode attention."""
import argparse
import torch
import triton
import triton.language as tl
import torch_npu  # noqa: F401 -- registers torch.npu


@triton.jit
def _mha_decode_paged_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    seqlen_ptr,
    bt_ptr,
    Sq,
    H,
    D,
    W,
    page_size,
    scale,
    IS_CAUSAL: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    b = pid // Sq
    qi = pid % Sq
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)
    kv_len = tl.load(seqlen_ptr + b)
    d = tl.arange(0, D_PAD)
    dmask = d < D
    q_base = ((b64 * Sq + qi) * H + h64) * D
    qv = tl.load(q_ptr + q_base + d, mask=dmask, other=0.0).to(tl.float32)

    m_i = -1.0e38
    l_i = 0.0
    acc = tl.zeros([D_PAD], dtype=tl.float32)
    limit = qi + kv_len - Sq
    num_tiles = (kv_len + BLOCK_N - 1) // BLOCK_N
    for t in tl.range(0, num_tiles):
        p = t * BLOCK_N + tl.arange(0, BLOCK_N)
        load_mask = p < kv_len
        nmask = load_mask
        if IS_CAUSAL:
            nmask = nmask & (p <= limit)
        page = p // page_size
        off = p - page * page_size
        page_id = tl.load(bt_ptr + b64 * W + page, mask=load_mask, other=0)
        row = page_id.to(tl.int64) * page_size + off
        kv_base = row * (H.to(tl.int64) * D) + h64 * D
        kidx = kv_base[:, None] + d[None, :]
        k_mask = load_mask[:, None] & dmask[None, :]
        k_tile = tl.load(k_ptr + kidx, mask=k_mask, other=0.0).to(tl.float32)
        v_tile = tl.load(v_ptr + kidx, mask=k_mask, other=0.0).to(tl.float32)
        scores = scale * tl.sum(k_tile * qv[None, :], axis=1)
        scores = tl.where(nmask, scores, -1.0e38)
        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.where(nmask, tl.exp(scores - m_new), 0.0)
        l_i = alpha * l_i + tl.sum(probs, axis=0)
        acc = alpha * acc + tl.sum(probs[:, None] * v_tile, axis=0)
        m_i = m_new

    out = tl.where(l_i > 0.0, acc / l_i, 0.0)
    tl.store(o_ptr + q_base + d, out.to(o_ptr.dtype.element_ty), mask=dmask)


@triton.jit
def _mha_decode_paged_split(
    q_ptr,
    k_ptr,
    v_ptr,
    part_ptr,
    max_ptr,
    sum_ptr,
    seqlen_ptr,
    bt_ptr,
    Sq,
    H,
    D,
    W,
    page_size,
    scale,
    IS_CAUSAL: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    s = tl.program_id(1)
    h = pid % H
    row_idx = pid // H
    b = row_idx // Sq
    qi = row_idx % Sq
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)
    kv_len = tl.load(seqlen_ptr + b)
    d = tl.arange(0, D_PAD)
    dmask = d < D
    q_base = ((b64 * Sq + qi) * H + h64) * D
    qv = tl.load(q_ptr + q_base + d, mask=dmask, other=0.0).to(tl.float32)
    m_i = -1.0e38
    l_i = 0.0
    acc = tl.zeros([D_PAD], dtype=tl.float32)
    limit = qi + kv_len - Sq
    total_tiles = (kv_len + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (total_tiles + SPLIT - 1) // SPLIT
    t_start = s * tiles_per_split
    t_end = tl.minimum(total_tiles, (s + 1) * tiles_per_split)
    for t in tl.range(t_start, t_end):
        p = t * BLOCK_N + tl.arange(0, BLOCK_N)
        load_mask = p < kv_len
        nmask = load_mask
        if IS_CAUSAL:
            nmask = nmask & (p <= limit)
        page = p // page_size
        off = p - page * page_size
        page_id = tl.load(bt_ptr + b64 * W + page, mask=load_mask, other=0)
        row = page_id.to(tl.int64) * page_size + off
        kv_base = row * (H.to(tl.int64) * D) + h64 * D
        kidx = kv_base[:, None] + d[None, :]
        k_mask = load_mask[:, None] & dmask[None, :]
        k_tile = tl.load(k_ptr + kidx, mask=k_mask, other=0.0).to(tl.float32)
        v_tile = tl.load(v_ptr + kidx, mask=k_mask, other=0.0).to(tl.float32)
        scores = scale * tl.sum(k_tile * qv[None, :], axis=1)
        scores = tl.where(nmask, scores, -1.0e38)
        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.where(nmask, tl.exp(scores - m_new), 0.0)
        l_i = alpha * l_i + tl.sum(probs, axis=0)
        acc = alpha * acc + tl.sum(probs[:, None] * v_tile, axis=0)
        m_i = m_new
    part_off = ((row_idx * H + h64) * SPLIT + s) * D
    tl.store(part_ptr + part_off + d, acc)
    stat_off = (row_idx * H + h64) * SPLIT + s
    tl.store(max_ptr + stat_off, m_i)
    tl.store(sum_ptr + stat_off, l_i)


@triton.jit
def _mha_decode_paged_combine(
    part_ptr,
    max_ptr,
    sum_ptr,
    o_ptr,
    Sq,
    H,
    D,
    D_PAD: tl.constexpr,
    SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    b = pid // Sq
    qi = pid % Sq
    row_idx = b * Sq + qi
    d = tl.arange(0, D_PAD)
    dmask = d < D
    stat_base = (row_idx * H + h) * SPLIT
    part_base = stat_base * D
    m_global = -1.0e38
    for s in tl.static_range(0, SPLIT):
        ms = tl.load(max_ptr + stat_base + s)
        ls = tl.load(sum_ptr + stat_base + s)
        m_global = tl.maximum(m_global, tl.where(ls > 0.0, ms, -1.0e38))
    num = tl.zeros([D_PAD], dtype=tl.float32)
    den = 0.0
    for s in tl.static_range(0, SPLIT):
        ms = tl.load(max_ptr + stat_base + s)
        ls = tl.load(sum_ptr + stat_base + s)
        w = tl.where(ls > 0.0, tl.exp(ms - m_global), 0.0)
        acc = tl.load(part_ptr + part_base + s * D + d)
        num += w * acc
        den += w * ls
    out = tl.where(den > 0.0, num / den, 0.0)
    o_base = ((row_idx * H + h) * D)
    tl.store(o_ptr + o_base + d, out.to(o_ptr.dtype.element_ty), mask=dmask)



@triton.jit
def _mha_decode_paged_hb(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    seqlen_ptr,
    bt_ptr,
    Sq,
    H,
    D,
    W,
    page_size,
    scale,
    IS_CAUSAL: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    hb = tl.program_id(1)
    b = pid // Sq
    qi = pid % Sq
    b64 = b.to(tl.int64)
    h0 = hb * HEAD_BLOCK
    head = h0 + tl.arange(0, HEAD_BLOCK)
    d = tl.arange(0, D_PAD)
    dmask = d < D
    kv_len = tl.load(seqlen_ptr + b)
    q_idx = ((b64 * Sq + qi) * H + head[:, None]) * D + d[None, :]
    qv = tl.load(q_ptr + q_idx, mask=dmask[None, :], other=0.0).to(tl.float32)

    m_i = tl.zeros([HEAD_BLOCK], dtype=tl.float32) - 1.0e38
    l_i = tl.zeros([HEAD_BLOCK], dtype=tl.float32)
    acc = tl.zeros([HEAD_BLOCK, D_PAD], dtype=tl.float32)
    limit = qi + kv_len - Sq
    num_tiles = (kv_len + BLOCK_N - 1) // BLOCK_N
    col = tl.arange(0, HEAD_BLOCK * D_PAD)
    for t in tl.range(0, num_tiles):
        p = t * BLOCK_N + tl.arange(0, BLOCK_N)
        load_mask = p < kv_len
        nmask = load_mask
        if IS_CAUSAL:
            nmask = nmask & (p <= limit)
        page = p // page_size
        off = p - page * page_size
        page_id = tl.load(bt_ptr + b64 * W + page, mask=load_mask, other=0)
        row = page_id.to(tl.int64) * page_size + off
        row_base = row[:, None] * (H.to(tl.int64) * D) + h0 * D + col[None, :]
        k_flat = tl.load(k_ptr + row_base, mask=load_mask[:, None], other=0.0).to(tl.float32)
        k3 = tl.reshape(k_flat, (BLOCK_N, HEAD_BLOCK, D_PAD))
        scores = scale * tl.sum(k3 * qv[None, :, :], axis=2)
        scores = tl.where(nmask[:, None], scores, -1.0e38)
        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        probs = tl.where(nmask[:, None], tl.exp(scores - m_new[None, :]), 0.0)
        l_i = alpha * l_i + tl.sum(probs, axis=0)
        v_flat = tl.load(v_ptr + row_base, mask=load_mask[:, None], other=0.0).to(tl.float32)
        v3 = tl.reshape(v_flat, (BLOCK_N, HEAD_BLOCK, D_PAD))
        acc = alpha[:, None] * acc + tl.sum(probs[:, :, None] * v3, axis=0)
        m_i = m_new

    out = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    o_idx = ((b64 * Sq + qi) * H + head[:, None]) * D + d[None, :]
    tl.store(o_ptr + o_idx, out.to(o_ptr.dtype.element_ty), mask=dmask[None, :])



def mha_decode_paged(
    q,
    k,
    v,
    real_seqlen_kv,
    block_table,
    page_size=128,
    is_causal=False,
    block_n=None,
    split=None,
    head_block=None,
):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    real_seqlen_kv = real_seqlen_kv.contiguous()
    block_table = block_table.contiguous()
    B, Sq, H, D = q.shape
    W = block_table.shape[1]
    out = torch.empty((B, Sq, H, D), dtype=q.dtype, device=q.device)
    scale = float(D ** -0.5)
    d_pad = 1 << (D - 1).bit_length()
    base_programs = B * Sq * H
    if head_block is None and split is None and base_programs >= 128 and H % 8 == 0 and D == d_pad:
        head_block = 8
    if head_block is not None:
        if block_n is None:
            block_n = 32
        assert H % head_block == 0 and D == d_pad
        grid = (B * Sq, H // head_block)
        _mha_decode_paged_hb[grid](
            q, k, v, out, real_seqlen_kv, block_table,
            Sq, H, D, W, int(page_size), scale,
            IS_CAUSAL=bool(is_causal), D_PAD=d_pad,
            BLOCK_N=int(block_n), HEAD_BLOCK=int(head_block), num_warps=4,
        )
        return out
    if block_n is None:
        block_n = 128 if (Sq > 1 or B * Sq * H >= 128) else 64
    if split is None:
        if base_programs == 32:
            split = 4
        elif base_programs == 64 and Sq > 1:
            split = 2
        elif base_programs >= 32:
            split = 1
        else:
            need = max(1, (56 + base_programs - 1) // base_programs)
            split = 1
            while split < need and split < 8:
                split *= 2
    if split > 1:
        part = torch.empty((B * Sq * H * split, D), dtype=torch.float32, device=q.device)
        pmax = torch.empty((B * Sq * H * split,), dtype=torch.float32, device=q.device)
        psum = torch.empty((B * Sq * H * split,), dtype=torch.float32, device=q.device)
        _mha_decode_paged_split[(B * Sq * H, split)](
            q, k, v, part, pmax, psum, real_seqlen_kv, block_table,
            Sq, H, D, W, int(page_size), scale,
            IS_CAUSAL=bool(is_causal), D_PAD=d_pad, BLOCK_N=int(block_n), SPLIT=int(split), num_warps=4,
        )
        _mha_decode_paged_combine[(B * Sq, H)](
            part, pmax, psum, out,
            Sq, H, D, D_PAD=d_pad, SPLIT=int(split), num_warps=4,
        )
    else:
        grid = (B * Sq, H)
        _mha_decode_paged_kernel[grid](
            q, k, v, out, real_seqlen_kv, block_table,
            Sq, H, D, W, int(page_size), scale,
            IS_CAUSAL=bool(is_causal), D_PAD=d_pad, BLOCK_N=int(block_n), num_warps=4,
        )
    return out


def golden_mha_decode_paged(
    q,
    k,
    v,
    real_seqlen_kv,
    block_table,
    page_size=128,
    is_causal=False,
):
    """Independent CPU PyTorch float32 reference for paged MHA decode."""
    B, Sq, H, D = q.shape
    outs = []
    for b in range(B):
        kv_len = int(real_seqlen_kv[b].item())
        if kv_len == 0:
            outs.append(torch.zeros((1, Sq, H, D), dtype=q.dtype))
            continue
        pos = torch.arange(kv_len)
        page = pos // page_size
        off = pos % page_size
        phys = block_table[b, page].to(torch.int64) * page_size + off
        kl = k[phys].to(torch.float32).transpose(0, 1)
        vl = v[phys].to(torch.float32).transpose(0, 1)
        qb = q[b].to(torch.float32).transpose(0, 1)
        scores = (qb @ kl.transpose(1, 2)) * (D ** -0.5)
        if is_causal:
            last = torch.arange(Sq)[:, None] + kv_len - Sq
            vis = torch.arange(kv_len)[None, :] <= last
            scores = scores.masked_fill(~vis, float("-inf"))
        probs = scores.softmax(-1).nan_to_num(0.0)
        outs.append((probs @ vl).transpose(0, 1).unsqueeze(0).to(q.dtype))
    return torch.cat(outs, 0)


def _make_case(B, Sq, H, D, N_kv, W, kv_lens, page_size, dtype=torch.float16, seed=0):
    torch.manual_seed(seed)
    q = (torch.randn(B, Sq, H, D) * 0.5).to(dtype)
    k = (torch.randn(N_kv, H, D) * 0.5).to(dtype)
    v = (torch.randn(N_kv, H, D) * 0.5).to(dtype)
    seq = torch.tensor(kv_lens, dtype=torch.int32)
    npages = N_kv // page_size
    rows = []
    for _ in range(B):
        rows.append(torch.randperm(npages)[:W].to(torch.int32))
    bt = torch.stack(rows, 0)
    return q, k, v, seq, bt


def _check(B, Sq, H, D, N_kv, W, kv_lens, page_size, is_causal=False, dtype=torch.float16, seed=0):
    q, k, v, seq, bt = _make_case(B, Sq, H, D, N_kv, W, kv_lens, page_size, dtype, seed)
    dev = torch.device("npu")
    got = mha_decode_paged(
        q.to(dev), k.to(dev), v.to(dev), seq.to(dev), bt.to(dev),
        page_size=page_size, is_causal=is_causal, block_n=64,
    )
    ref = golden_mha_decode_paged(q, k, v, seq, bt, page_size=page_size, is_causal=is_causal)
    atol = 1e-3 if dtype == torch.float16 else 5e-3
    torch.testing.assert_close(got.cpu(), ref, atol=atol, rtol=atol)


def run_L0():
    _check(1, 1, 2, 64, 128, 2, [128], 64, False, torch.float16, seed=1)
    _check(1, 1, 2, 64, 128, 2, [128], 64, True, torch.float16, seed=2)


def run_L1():
    _check(2, 4, 2, 64, 256, 4, [200, 100], 64, True, torch.float16, seed=3)
    _check(1, 1, 4, 128, 512, 4, [300], 128, False, torch.float16, seed=4)


def run_L2():
    _check(2, 1, 8, 64, 1024, 4, [1024, 768], 256, False, torch.float16, seed=5)
    _check(1, 4, 8, 64, 1024, 4, [1000], 256, True, torch.float16, seed=6)


def run_boundary():
    _check(1, 1, 2, 64, 128, 2, [0], 64, False, torch.float16, seed=7)
    _check(1, 1, 2, 64, 128, 2, [1], 64, True, torch.float16, seed=8)
    _check(1, 4, 2, 64, 128, 2, [1], 64, True, torch.float16, seed=9)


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

"""Chain speculative sampling: verify draft chains and draw the residual token."""
import torch
import triton
import triton.language as tl


@triton.jit
def _chain_uniform(Seed, Offset, U, D):
    b = tl.program_id(0)
    sd = tl.load(Seed).to(tl.int32)
    of = tl.load(Offset).to(tl.int32)
    for j in range(D):
        x = b * 1597334677 + j * 104729 + sd * 1664525 + of * 1013904223 + 12345
        x = x & 0x7FFFFFFF
        x = x ^ (x // 32768)
        x = (x * 1597334677) & 0x7FFFFFFF
        x = x ^ (x // 8192)
        x = (x * 22695477) & 0x7FFFFFFF
        x = x ^ (x // 4096)
        h = x & 0xFFFFFF
        tl.store(U + b * D + j, h.to(tl.float32) / 16777216.0)


@triton.jit
def _pick_u_prep(Probs, Totals, Partials, V, NB, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = b * V
    total = tl.zeros((), tl.float32)
    for j in range(NB):
        idx = j * BLOCK + tl.arange(0, BLOCK)
        p = tl.load(Probs + base + idx, idx < V, 0.0)
        s = tl.sum(p, 0)
        tl.store(Partials + b * NB + j, s)
        total += s
    tl.store(Totals + b, total)


@triton.jit
def _pick_u(Probs, Totals, Partials, U, Out, V, NB, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    u = tl.load(U + b)
    total = tl.load(Totals + b)
    target = u * total
    cum = tl.zeros((), tl.float32)
    fb = tl.zeros((), tl.int32)
    base_cum = tl.zeros((), tl.float32)
    found = tl.zeros((), tl.int32)
    for j in range(NB):
        ps = tl.load(Partials + b * NB + j)
        hit = (cum + ps) > target
        first = (found == 0) & hit
        fb = tl.where(first, j, fb)
        base_cum = tl.where(first, cum, base_cum)
        found = tl.where(first, 1, found)
        cum += ps
    blen = tl.minimum(BLOCK, V - fb * BLOCK)
    acc = base_cum
    chosen = tl.zeros((), tl.int32) - 1
    lastpos = tl.zeros((), tl.int32) - 1
    bbase = fb * BLOCK
    for q in range(blen):
        pv = tl.load(Probs + b * V + bbase + q)
        lastpos = tl.where(pv > 0.0, bbase + q, lastpos)
        acc += pv
        take = (chosen < 0) & (acc > target)
        chosen = tl.where(take, bbase + q, chosen)
    chosen = tl.where(chosen < 0, lastpos, chosen)
    tl.store(Out + b, chosen)


def _draw_u(probs, u):
    p = probs.contiguous()
    b_sz, v = p.shape
    nb = triton.cdiv(v, 1024)
    totals = torch.empty(b_sz, dtype=torch.float32, device=p.device)
    partials = torch.empty((b_sz, nb), dtype=torch.float32, device=p.device)
    out = torch.empty(b_sz, dtype=torch.int32, device=p.device)
    _pick_u_prep[(b_sz,)](p, totals, partials, v, nb, 1024)
    _pick_u[(b_sz,)](p, totals, partials, u.contiguous(), out, v, nb, 1024)
    return out


@triton.jit
def _chain_u(b, j, sd, of):
    x = b * 1597334677 + j * 104729 + sd * 1664525 + of * 1013904223 + 12345
    x = x & 0x7FFFFFFF
    x = x ^ (x // 32768)
    x = (x * 1597334677) & 0x7FFFFFFF
    x = x ^ (x // 8192)
    x = (x * 22695477) & 0x7FFFFFFF
    x = x ^ (x // 4096)
    h = x & 0xFFFFFF
    return h.to(tl.float32) / 16777216.0


@triton.jit
def _chain_verify(DraftProbs, TargetProbs, DraftIds, Seed, Offset, Num, Ufinal, N, V):
    b = tl.program_id(0)
    sd = tl.load(Seed).to(tl.int32)
    of = tl.load(Offset).to(tl.int32)
    alive = tl.zeros((), tl.int32) + 1
    num = tl.zeros((), tl.int32)
    for j in range(N):
        u = _chain_u(b, j, sd, of)
        eid = tl.load(DraftIds + b * N + j)
        d = tl.load(DraftProbs + b * N * V + j * V + eid)
        q = tl.load(TargetProbs + b * (N + 1) * V + j * V + eid)
        ok = ((u * d) < q).to(tl.int32)
        alive = alive & ok
        num += alive
    tl.store(Num + b, num)
    tl.store(Ufinal + b, _chain_u(b, N, sd, of))


@triton.jit
def _chain_sum(DraftProbs, TargetProbs, Num, Partials, N, V, NB, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1)
    row = tl.load(Num + b)
    base_d = b * N * V
    base_t = b * (N + 1) * V
    trow = base_t + row * V
    has_d = row < N
    drow = base_d + tl.where(has_d, row, 0) * V
    offs = j * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    pt = tl.load(TargetProbs + trow + offs, m, 0.0)
    pd = tl.load(DraftProbs + drow + offs, m & has_d, 0.0)
    p = tl.maximum(pt - pd, 0.0)
    tl.store(Partials + b * NB + j, tl.sum(p, 0))


@triton.jit
def _chain_pick(DraftProbs, TargetProbs, DraftIds, Num, Ufinal, Partials, Tokens,
                N, V, NB, BLOCK: tl.constexpr, SP: tl.constexpr):
    b = tl.program_id(0)
    row = tl.load(Num + b)
    base_d = b * N * V
    base_t = b * (N + 1) * V
    trow = base_t + row * V
    has_d = row < N
    drow = base_d + tl.where(has_d, row, 0) * V
    ps_offs = tl.arange(0, SP)
    ps = tl.load(Partials + b * NB + ps_offs, ps_offs < NB, 0.0)
    cs = tl.cumsum(ps, 0)
    total = tl.sum(ps, 0)
    target = tl.load(Ufinal + b) * total
    fb = tl.min(tl.where(cs > target, ps_offs, NB), 0)
    base_cum = tl.sum(tl.where(ps_offs < fb, ps, 0.0), 0)
    fb = tl.where(fb == NB, 0, fb)
    offs = fb * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    pt = tl.load(TargetProbs + trow + offs, m, 0.0)
    pd = tl.load(DraftProbs + drow + offs, m & has_d, 0.0)
    p = tl.maximum(pt - pd, 0.0)
    rem = target - base_cum
    CH: tl.constexpr = 128
    NCH: tl.constexpr = BLOCK // CH
    p2 = tl.reshape(p, (NCH, CH))
    csums = tl.sum(p2, 1)
    c_offs = tl.arange(0, NCH)
    ccs = tl.cumsum(csums, 0)
    ci_raw = tl.min(tl.where(ccs > rem, c_offs, NCH), 0)
    no_hit = ci_raw >= NCH
    ci = tl.where(no_hit, 0, ci_raw)
    cbase = tl.sum(tl.where(c_offs < ci, csums, 0.0), 0)
    sub_offs = fb * BLOCK + ci * CH + tl.arange(0, CH)
    ms = sub_offs < V
    pt2 = tl.load(TargetProbs + trow + sub_offs, ms, 0.0)
    pd2 = tl.load(DraftProbs + drow + sub_offs, ms & has_d, 0.0)
    psub = tl.maximum(pt2 - pd2, 0.0)
    cumv = cbase + tl.cumsum(psub, 0)
    big = 2147483647
    cand = tl.min(tl.where(cumv > rem, sub_offs, big), 0)
    last_sub = tl.max(tl.where(psub > 0.0, sub_offs, -1), 0)
    last_full = tl.max(tl.where(p > 0.0, offs, -1), 0)
    last = tl.where(no_hit, last_full, last_sub)
    tok = tl.where(cand < big, cand, last)
    for j in range(N + 1):
        jj = tl.maximum(tl.minimum(j, N - 1), 0)
        dj = tl.load(DraftIds + b * N + jj)
        val = tl.where(j == row, tok, tl.where(j < row, dj, -1))
        tl.store(Tokens + b * (N + 1) + j, val)


def chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset):
    b, n, vocab = draft_probs.shape
    dp = draft_probs.contiguous()
    tp = target_probs.reshape(b, n + 1, vocab).contiguous()
    ids = draft_token_ids.reshape(b, n).contiguous()
    seed_c = seed.contiguous()
    offset_c = offset.contiguous()
    nb = triton.cdiv(vocab, 1024)
    sp = triton.next_power_of_2(nb)
    num = torch.empty(b, dtype=torch.int32, device=dp.device)
    u_final = torch.empty(b, dtype=torch.float32, device=dp.device)
    partials = torch.empty((b, nb), dtype=torch.float32, device=dp.device)
    tokens = torch.empty((b, n + 1), dtype=torch.int32, device=dp.device)
    _chain_verify[(b,)](dp, tp, ids, seed_c, offset_c, num, u_final, n, vocab)
    _chain_sum[(b, nb)](dp, tp, num, partials, n, vocab, nb, 1024)
    _chain_pick[(b,)](dp, tp, ids, num, u_final, partials, tokens,
                      n, vocab, nb, 1024, sp)
    return tokens, num

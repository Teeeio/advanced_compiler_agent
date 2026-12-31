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


@triton.jit
def _sel_token(p, blk_start, base_cum, thr, V, BLOCK: tl.constexpr):
    rem = thr - base_cum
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
    row_ids = tl.arange(0, NCH)[:, None]
    psub = tl.sum(tl.where(row_ids == ci, p2, 0.0), axis=0)
    rem_sub = rem - cbase
    sub_cs = tl.cumsum(psub, 0)
    sub_base = blk_start + ci * CH
    sub_offs = sub_base + tl.arange(0, CH)
    ms = sub_offs < V
    big = 2147483647
    cand = tl.min(tl.where((sub_cs > rem_sub) & ms, sub_offs, big), 0)
    last_sub = tl.max(tl.where((psub > 0.0) & ms, sub_offs, -1), 0)
    offs = blk_start + tl.arange(0, BLOCK)
    last_full = tl.max(tl.where((p > 0.0) & (offs < V), offs, -1), 0)
    last = tl.where(no_hit, last_full, last_sub)
    return tl.where(cand < big, cand, last)


@triton.jit
def _sel_token_c(ChunkSums, b, NB, hit_blk, base_cum, thr, V, TargetRow,
                 NCH: tl.constexpr, CH: tl.constexpr, BLOCK: tl.constexpr):
    rem = thr - base_cum
    c_offs = tl.arange(0, NCH)
    cs = tl.load(ChunkSums + (b * NB + hit_blk) * NCH + c_offs)
    ccs = tl.cumsum(cs, 0)
    ci_raw = tl.min(tl.where(ccs > rem, c_offs, NCH), 0)
    no_hit = ci_raw >= NCH
    last_c = tl.max(tl.where(cs > 0.0, c_offs, -1), 0)
    ci = tl.where(no_hit, tl.maximum(last_c, 0), ci_raw)
    cbase = tl.sum(tl.where(c_offs < ci, cs, 0.0), 0)
    sub_base = hit_blk * BLOCK + ci * CH
    sub_offs = sub_base + tl.arange(0, CH)
    ms = sub_offs < V
    psub = tl.load(TargetRow + sub_offs, ms, 0.0)
    sub_cs = tl.cumsum(psub, 0)
    rem_sub = rem - cbase
    big = 2147483647
    cand = tl.min(tl.where((sub_cs > rem_sub) & ms, sub_offs, big), 0)
    last_sub = tl.max(tl.where((psub > 0.0) & ms, sub_offs, -1), 0)
    tok_norm = tl.where(cand < big, cand, last_sub)
    return tl.where(no_hit, last_sub, tok_norm)


@triton.jit
def _chain_fused(DraftProbs, TargetProbs, DraftIds, Seed, Offset, Tokens, Num, BSum,
                 N, V, NB, BLOCK: tl.constexpr, SP: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(0)
    sd = tl.load(Seed).to(tl.int32)
    of = tl.load(Offset).to(tl.int32)
    alive = tl.zeros((), tl.int32) + 1
    row = tl.zeros((), tl.int32)
    for j in range(N):
        if alive == 1:
            u = _chain_u(b, j, sd, of)
            eid = tl.load(DraftIds + b * N + j)
            d = tl.load(DraftProbs + b * N * V + j * V + eid)
            q = tl.load(TargetProbs + b * (N + 1) * V + j * V + eid)
            ok = ((u * d) < q).to(tl.int32)
            alive = alive & ok
            row += alive
    tl.store(Num + b, row)
    base_t = b * (N + 1) * V
    trow = base_t + row * V
    base_d = b * N * V
    drow = base_d + tl.where(row < N, row, 0) * V
    idxs = tl.arange(0, SP)
    tl.store(BSum + b * SP + idxs, tl.zeros((SP,), tl.float32))
    scanned_sum = tl.zeros((), tl.float32)
    next_blk = tl.zeros((), tl.int32)
    picked = tl.zeros((), tl.int32) - 1
    accepted = tl.zeros((), tl.int32)
    limit = tl.where(row < N, K, 1)
    for m in range(K):
        if (accepted == 0) & (m < limit):
            um = _chain_u(b, N + 2 * m, sd, of)
            rm = _chain_u(b, N + 2 * m + 1, sd, of)
            for jb in range(NB):
                if (accepted == 0) & (jb >= next_blk) & (scanned_sum <= um):
                    offs = jb * BLOCK + tl.arange(0, BLOCK)
                    valid = tl.minimum(tl.maximum((V - offs).to(tl.float32), 0.0), 1.0)
                    safe = tl.minimum(offs, V - 1)
                    qb = tl.load(TargetProbs + trow + safe) * valid
                    s = tl.sum(qb, 0)
                    tl.store(BSum + b * SP + jb, s)
                    scanned_sum = scanned_sum + s
                    next_blk = jb + 1
            ts = tl.load(BSum + b * SP + idxs)
            cum = tl.cumsum(ts, 0)
            hit_raw = tl.min(tl.where(cum > um, idxs, NB), 0)
            last_blk = tl.max(tl.where(ts > 0.0, idxs, -1), 0)
            hit_blk = tl.where(hit_raw >= NB, tl.maximum(last_blk, 0), hit_raw)
            base_cum = tl.sum(tl.where(idxs < hit_blk, ts, 0.0), 0)
            offs2 = hit_blk * BLOCK + tl.arange(0, BLOCK)
            ms2 = offs2 < V
            qb2 = tl.load(TargetProbs + trow + offs2, ms2, 0.0)
            tok = _sel_token(qb2, hit_blk * BLOCK, base_cum, um, V, BLOCK)
            tok_safe = tl.maximum(tok, 0)
            qv = tl.load(TargetProbs + trow + tok_safe)
            if row == N:
                if tok >= 0:
                    picked = tok
                    accepted = 1
            else:
                dv = tl.load(DraftProbs + drow + tok_safe)
                if (tok >= 0) & ((rm * qv) < (qv - dv)):
                    picked = tok
                    accepted = 1
    if (row < N) & (accepted == 0):
        total = tl.zeros((), tl.float32)
        for jb in range(NB):
            offs = jb * BLOCK + tl.arange(0, BLOCK)
            msk = offs < V
            qb = tl.load(TargetProbs + trow + offs, msk, 0.0)
            db = tl.load(DraftProbs + drow + offs, msk, 0.0)
            p = tl.maximum(qb - db, 0.0)
            s = tl.sum(p, 0)
            tl.store(BSum + b * SP + jb, s)
            total = total + s
        ufb = _chain_u(b, N + 2 * K, sd, of)
        thr = ufb * total
        ts = tl.load(BSum + b * SP + idxs)
        cum = tl.cumsum(ts, 0)
        hit_raw = tl.min(tl.where(cum > thr, idxs, NB), 0)
        last_blk = tl.max(tl.where(ts > 0.0, idxs, -1), 0)
        hit_blk = tl.where(hit_raw >= NB, tl.maximum(last_blk, 0), hit_raw)
        base_cum = tl.sum(tl.where(idxs < hit_blk, ts, 0.0), 0)
        offs2 = hit_blk * BLOCK + tl.arange(0, BLOCK)
        msk2 = offs2 < V
        qb2 = tl.load(TargetProbs + trow + offs2, msk2, 0.0)
        db2 = tl.load(DraftProbs + drow + offs2, msk2, 0.0)
        p2 = tl.maximum(qb2 - db2, 0.0)
        picked = _sel_token(p2, hit_blk * BLOCK, base_cum, thr, V, BLOCK)
    for j in range(N + 1):
        jj = tl.maximum(tl.minimum(j, N - 1), 0)
        dj = tl.load(DraftIds + b * N + jj)
        val = tl.where(j == row, picked, tl.where(j < row, dj, -1))
        tl.store(Tokens + b * (N + 1) + j, val)


@triton.jit
def _chain_tsum(DraftProbs, TargetProbs, DraftIds, Seed, Offset, Partials,
                ChunkPartials, N, V, NB, G, NITER_B,
                BLOCK: tl.constexpr, SP: tl.constexpr):
    CH: tl.constexpr = 128
    NCH: tl.constexpr = BLOCK // CH
    b = tl.program_id(0)
    g = tl.program_id(1)
    sd = tl.load(Seed).to(tl.int32)
    of = tl.load(Offset).to(tl.int32)
    alive = tl.zeros((), tl.int32) + 1
    row = tl.zeros((), tl.int32)
    for jj in range(N):
        u = _chain_u(b, jj, sd, of)
        eid = tl.load(DraftIds + b * N + jj)
        d = tl.load(DraftProbs + b * N * V + jj * V + eid)
        q = tl.load(TargetProbs + b * (N + 1) * V + jj * V + eid)
        ok = ((u * d) < q).to(tl.int32)
        alive = alive & ok
        row += alive
    trow = b * (N + 1) * V + row * V
    for it in range(NITER_B):
        j = g + it * G
        if j < NB:
            offs = j * BLOCK + tl.arange(0, BLOCK)
            msk = offs < V
            qb = tl.load(TargetProbs + trow + offs, msk, 0.0)
            p2c = tl.reshape(qb, (NCH, CH))
            csums = tl.sum(p2c, 1)
            tl.store(Partials + b * SP + j, tl.sum(csums, 0))
            tl.store(ChunkPartials + (b * NB + j) * NCH + tl.arange(0, NCH), csums)


@triton.jit
def _chain_select(DraftProbs, TargetProbs, DraftIds, Seed, Offset, Partials,
                  ChunkPartials, Tokens, Num, N, V, NB,
                  BLOCK: tl.constexpr, SP: tl.constexpr, K: tl.constexpr):
    CH: tl.constexpr = 128
    NCH: tl.constexpr = BLOCK // CH
    b = tl.program_id(0)
    sd = tl.load(Seed).to(tl.int32)
    of = tl.load(Offset).to(tl.int32)
    alive = tl.zeros((), tl.int32) + 1
    row = tl.zeros((), tl.int32)
    for jj in range(N):
        u = _chain_u(b, jj, sd, of)
        eid = tl.load(DraftIds + b * N + jj)
        d = tl.load(DraftProbs + b * N * V + jj * V + eid)
        q = tl.load(TargetProbs + b * (N + 1) * V + jj * V + eid)
        ok = ((u * d) < q).to(tl.int32)
        alive = alive & ok
        row += alive
    tl.store(Num + b, row)
    base_t = b * (N + 1) * V
    trow = base_t + row * V
    drow = b * N * V + tl.where(row < N, row, 0) * V
    idxs = tl.arange(0, SP)
    ts = tl.load(Partials + b * SP + idxs, idxs < NB, 0.0)
    total_t = tl.sum(ts, 0)
    picked = tl.zeros((), tl.int32) - 1
    accepted = tl.zeros((), tl.int32)
    limit = tl.where(row < N, K, 1)
    for m in range(K):
        if (accepted == 0) & (m < limit):
            um = _chain_u(b, N + 2 * m, sd, of)
            rm = _chain_u(b, N + 2 * m + 1, sd, of)
            thr = um * total_t
            cum = tl.cumsum(ts, 0)
            hit_raw = tl.min(tl.where(cum > thr, idxs, NB), 0)
            last_blk = tl.max(tl.where(ts > 0.0, idxs, -1), 0)
            hit_blk = tl.where(hit_raw >= NB, tl.maximum(last_blk, 0), hit_raw)
            base_cum = tl.sum(tl.where(idxs < hit_blk, ts, 0.0), 0)
            tok = _sel_token_c(ChunkPartials, b, NB, hit_blk, base_cum, thr, V,
                               TargetProbs + trow, NCH, CH, BLOCK)
            tok_safe = tl.maximum(tok, 0)
            qv = tl.load(TargetProbs + trow + tok_safe)
            if row == N:
                if tok >= 0:
                    picked = tok
                    accepted = 1
            else:
                dv = tl.load(DraftProbs + drow + tok_safe)
                if (tok >= 0) & ((rm * qv) < (qv - dv)):
                    picked = tok
                    accepted = 1
    if (row < N) & (accepted == 0):
        total = tl.zeros((), tl.float32)
        for jb in range(NB):
            offs = jb * BLOCK + tl.arange(0, BLOCK)
            msk = offs < V
            qb = tl.load(TargetProbs + trow + offs, msk, 0.0)
            db = tl.load(DraftProbs + drow + offs, msk, 0.0)
            p = tl.maximum(qb - db, 0.0)
            s = tl.sum(p, 0)
            tl.store(Partials + b * SP + jb, s)
            total = total + s
        ufb = _chain_u(b, N + 2 * K, sd, of)
        thr = ufb * total
        ts2 = tl.load(Partials + b * SP + idxs, idxs < NB, 0.0)
        cum = tl.cumsum(ts2, 0)
        hit_raw = tl.min(tl.where(cum > thr, idxs, NB), 0)
        last_blk = tl.max(tl.where(ts2 > 0.0, idxs, -1), 0)
        hit_blk = tl.where(hit_raw >= NB, tl.maximum(last_blk, 0), hit_raw)
        base_cum = tl.sum(tl.where(idxs < hit_blk, ts2, 0.0), 0)
        offs2 = hit_blk * BLOCK + tl.arange(0, BLOCK)
        ms2 = offs2 < V
        qb2 = tl.load(TargetProbs + trow + offs2, ms2, 0.0)
        db2 = tl.load(DraftProbs + drow + offs2, ms2, 0.0)
        p2 = tl.maximum(qb2 - db2, 0.0)
        picked = _sel_token(p2, hit_blk * BLOCK, base_cum, thr, V, BLOCK)
    for j in range(N + 1):
        jj = tl.maximum(tl.minimum(j, N - 1), 0)
        dj = tl.load(DraftIds + b * N + jj)
        val = tl.where(j == row, picked, tl.where(j < row, dj, -1))
        tl.store(Tokens + b * (N + 1) + j, val)


def chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset):
    b, n, vocab = draft_probs.shape
    dp = draft_probs.contiguous()
    tp = target_probs.reshape(b, n + 1, vocab).contiguous()
    ids = draft_token_ids.reshape(b, n).contiguous()
    seed_c = seed.contiguous()
    offset_c = offset.contiguous()
    if b <= 17:
        block = 4096
    else:
        block = 8192 if vocab >= 65536 else 4096
    nb = triton.cdiv(vocab, block)
    sp = triton.next_power_of_2(nb)
    nch = block // 128
    num = torch.empty(b, dtype=torch.int32, device=dp.device)
    tokens = torch.empty((b, n + 1), dtype=torch.int32, device=dp.device)
    if b <= 17:
        partials = torch.empty((b, sp), dtype=torch.float32, device=dp.device)
        chunk_partials = torch.empty((b, nb, nch), dtype=torch.float32,
                                     device=dp.device)
        gs = max(1, min(nb, 56 // b))
        niter_b = triton.cdiv(nb, gs)
        _chain_tsum[(b, gs)](dp, tp, ids, seed_c, offset_c, partials,
                             chunk_partials, n, vocab, nb, gs, niter_b,
                             block, sp)
        _chain_select[(b,)](dp, tp, ids, seed_c, offset_c, partials,
                            chunk_partials, tokens, num, n, vocab, nb, block, sp, 16)
    else:
        bsum = torch.empty((b, sp), dtype=torch.float32, device=dp.device)
        _chain_fused[(b,)](dp, tp, ids, seed_c, offset_c, tokens, num, bsum,
                           n, vocab, nb, block, sp, 16)
    return tokens, num

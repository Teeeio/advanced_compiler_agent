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


def chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset):
    b, n, vocab = draft_probs.shape
    ids = draft_token_ids.reshape(b, n).long()
    target = target_probs.reshape(b, n + 1, vocab)
    u = torch.empty((b, n + 1), dtype=torch.float32, device=draft_probs.device)
    sd = seed.reshape(1).to(torch.int32).contiguous()
    of = offset.reshape(1).to(torch.int32).contiguous()
    _chain_uniform[(b,)](sd, of, u, n + 1)
    d = draft_probs.gather(2, ids[..., None])[..., 0]
    q = target[:, :n].gather(2, ids[..., None])[..., 0]
    accept = (u[:, :n] * d < q).int()
    num = accept.cumprod(1).sum(1).to(torch.int32)
    padded = torch.cat([draft_probs, torch.zeros_like(draft_probs[:, :1])], dim=1)
    rows = num.long()
    at_idx = rows[:, None, None].expand(b, 1, vocab)
    residual = (target.gather(1, at_idx)[:, 0] - padded.gather(1, at_idx)[:, 0]).clamp_min(0)
    token = _draw_u(residual, u[:, n]).long()
    position = torch.arange(n + 1, device=ids.device)[None, :]
    drafts = torch.cat([ids, torch.full_like(ids[:, :1], -1)], dim=1)
    stop = rows[:, None]
    tokens = torch.where(position < stop, drafts,
                         torch.where(position == stop, token[:, None],
                                     torch.full_like(ids[:, :1], -1)))
    return tokens.to(torch.int32).contiguous(), num.to(torch.int32).contiguous()

# kernels

研究证据与源码摘录。未采用，不属于当前计分实现。源码摘录不构成独立实测入口。

```python
"""Source-kernel excerpts for independent review of Mamba2FwdOp research only.

This file is NOT a runnable entrypoint, NOT a measured artifact, and NOT an
independent implementation. Each excerpt is the exact @triton.jit function
body copied from the original module whose relative path and SHA256 are noted
immediately above it. Path/hash wrapper code, imports of mutable helpers, and
the Mamba2FwdOp classes are intentionally omitted. Only triton/tl imports are
added so the decorated excerpts are self-contained for AST/source review.

No excerpt here was recompiled, benchmarked, or verified on device by copying.
Original source fingerprints remain authoritative; see state_round3.json and
scan_round2.json in this directory. Canonical published PR173 candidate,
environment, and results are unchanged; no research candidate is adopted.
"""
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Original module: experiments/Mamba2FwdOp/weighted_input/mamba2_tiled.py
# Original SHA256: c516ea72f84b71ea868a87a3f24d2058f3b2271871aec1c7998f981f62178aa1
# Status: published PR173 baseline/reference excerpt (not a research candidate)
# Note: excerpt is not an independent measurement and is not an entrypoint.
# ---------------------------------------------------------------------------
@triton.jit
def _state_passing(STATE,DA,INIT,PREV,FINAL,H:tl.constexpr,
                   NC:tl.constexpr,Q:tl.constexpr,W:tl.constexpr,
                   HAS_INIT:tl.constexpr,WB:tl.constexpr):
    bh=tl.program_id(0)
    batch=bh//H
    head=bh%H
    w=tl.program_id(1)*WB+tl.arange(0,WB)
    current=tl.full((WB,),0,tl.float32)
    if HAS_INIT:
        current=tl.load(INIT+bh*W+w,w<W,other=0)
    for chunk in range(NC):
        plane=(batch*NC+chunk)*H+head
        tl.store(PREV+plane*W+w,current,w<W)
        decay=tl.exp(tl.load(DA+((batch*H+head)*NC+chunk)*Q+Q-1))
        state=tl.load(STATE+plane*W+w,w<W,other=0)
        current=current*decay+state
    tl.store(FINAL+bh*W+w,current,w<W)


# ---------------------------------------------------------------------------
# Original module: repairs/pr173-20261231/optimization-card4/scan_chunk128_round2/mamba2_scan_chunk128.py
# Original SHA256: 8af7bb356eb016a0c987bcf846afe37d80325e1c4601a98c56e50f50052a5c09
# Status: round2 research helper, used by experimental_not_adopted combo
# Note: excerpt is not an independent measurement and is not an entrypoint.
# ---------------------------------------------------------------------------
@triton.jit
def _scan_chunk128(X, CB, DA, DT, Cmat, PREV, Y,
                   H: tl.constexpr, G: tl.constexpr,
                   NC: tl.constexpr, Q: tl.constexpr,
                   P: tl.constexpr, N: tl.constexpr):
    plane = tl.program_id(0)
    head = plane % H
    chunk = (plane // H) % NC
    batch = plane // (H * NC)
    group = head // (H // G)
    t0 = tl.arange(0, 128)
    p = tl.arange(0, 64)
    n = tl.arange(0, 128)
    da_base = ((batch * H + head) * NC + chunk) * Q
    da0 = tl.load(DA + da_base + t0, t0 < Q, other=0.)
    dt0 = tl.load(DT + da_base + t0, t0 < Q, other=0.).to(tl.float32)

    cb_base = ((batch * NC + chunk) * G + group) * Q
    cb00 = tl.load(CB + (cb_base + t0[:, None]) * Q + t0[None, :],
                   (t0[:, None] < Q) & (t0[None, :] < Q), other=0.).to(tl.float32)

    w00 = cb00 * tl.exp(tl.minimum(da0[:, None] - da0[None, :], 0.)) * dt0[None, :]
    w00 = tl.where(t0[None, :] <= t0[:, None], w00, 0.).to(X.dtype.element_ty)

    x_base = (batch * NC * Q + chunk * Q) * H + head
    x0 = tl.load(X + (x_base + t0[:, None] * H) * P + p[None, :],
                 (t0[:, None] < Q) & (p[None, :] < P), other=0)

    intra0 = tl.dot(w00, x0)

    pv = tl.load(PREV + (plane * P + p[None, :]) * N + n[:, None],
                 (p[None, :] < P) & (n[:, None] < N), other=0)
    c_base = ((batch * NC * Q + chunk * Q) * G + group) * N
    c0 = tl.load(Cmat + (c_base + t0[:, None] * G * N) + n[None, :],
                 (t0[:, None] < Q) & (n[None, :] < N), other=0)
    hist0 = tl.dot(c0, pv)
    result0 = intra0 + hist0 * tl.exp(da0[:, None])

    y_base = (batch * NC * Q + chunk * Q) * H + head
    tl.store(Y + (y_base + t0[:, None] * H) * P + p[None, :],
             result0, (t0[:, None] < Q) & (p[None, :] < P))


# ---------------------------------------------------------------------------
# Original module: repairs/pr173-20261231/optimization-card4/fused_n128/mamba2_fused_n128.py
# Original SHA256: b152fe6dd281d4532d30839de42f23c259c11e0aceedefadb42e8cb1d5d08829
# Status: round2 research helper, used by experimental_not_adopted combo
# Note: excerpt is not an independent measurement and is not an entrypoint.
# ---------------------------------------------------------------------------
@triton.jit
def _fused_weighted_chunk_states_n128(X, DT, DA, B, STATE,
                                      H: tl.constexpr, G: tl.constexpr,
                                      NC: tl.constexpr, Q: tl.constexpr,
                                      P: tl.constexpr, N: tl.constexpr):
    plane = tl.program_id(0)
    head = plane % H
    chunk = (plane // H) % NC
    batch = plane // (H * NC)
    group = head // (H // G)
    p = tl.arange(0, 64)
    n = tl.arange(0, 128)
    k = tl.arange(0, 128)
    da_base = ((batch * H + head) * NC + chunk) * Q
    last = tl.load(DA + da_base + Q - 1)
    acc = tl.full((64, 128), 0, tl.float32)
    for step in range(triton.cdiv(Q, 128)):
        t = step * 128 + k
        a = tl.load(DA + da_base + t, t < Q, other=0).to(tl.float32)
        dt = tl.load(DT + da_base + t, t < Q, other=0).to(tl.float32)
        weight = tl.exp(tl.minimum(last - a, 0.0)) * dt
        xo = ((batch * NC * Q + chunk * Q + t[:, None]) * H + head) * P + p[None, :]
        xm = (t[:, None] < Q) & (p[None, :] < P)
        x = tl.load(X + xo, xm, other=0).to(tl.float32)
        prod = (weight[:, None] * x).to(X.dtype.element_ty)
        bv = tl.load(B + ((batch * NC * Q + chunk * Q + t[:, None]) * G + group) * N + n[None, :],
                     (t[:, None] < Q) & (n[None, :] < N), other=0)
        acc += tl.dot(tl.trans(prod), bv)
    tl.store(STATE + (plane * P + p[:, None]) * N + n[None, :],
             acc, (p[:, None] < P) & (n[None, :] < N))


# ---------------------------------------------------------------------------
# Original module: repairs/pr173-20261231/optimization-card4/state_round3_cpu/mamba2_state_prefetch_pipeline.py
# Original SHA256: 30af102016417d51594ddc2168ad8335eb88e931c6cb227ce07f862e60a9791c
# Status: round3 negative experiment, experimental_not_adopted
# Note: excerpt is not an independent measurement and is not an entrypoint.
# ---------------------------------------------------------------------------
@triton.jit
def _state_passing_state_prefetch(STATE, DA, INIT, PREV, FINAL,
                                  H: tl.constexpr, NC: tl.constexpr,
                                  Q: tl.constexpr, W: tl.constexpr,
                                  HAS_INIT: tl.constexpr, WB: tl.constexpr):
    bh = tl.program_id(0)
    batch = bh // H
    head = bh % H
    w = tl.program_id(1) * WB + tl.arange(0, WB)
    current = tl.full((WB,), 0, tl.float32)
    if HAS_INIT:
        current = tl.load(INIT + bh * W + w, w < W, other=0)
    state = tl.load(STATE + (batch * NC * H + head) * W + w, w < W, other=0)
    for chunk in range(NC):
        plane = (batch * NC + chunk) * H + head
        tl.store(PREV + plane * W + w, current, w < W)
        decay = tl.exp(tl.load(DA + ((batch * H + head) * NC + chunk) * Q + Q - 1))
        nxt = tl.load(STATE + (plane + H) * W + w,
                      (w < W) & (chunk + 1 < NC), other=0)
        current = current * decay + state
        state = nxt
    tl.store(FINAL + bh * W + w, current, w < W)


# ---------------------------------------------------------------------------
# Original module: repairs/pr173-20261231/optimization-card4/state_round3_cpu/mamba2_state_preload_decay.py
# Original SHA256: d3483d87f51c7f2a703f9cc15a5a6a57bfc1fa0e920a249f8448055355035ff7
# Status: round3 negative experiment, experimental_not_adopted
# Note: excerpt is not an independent measurement and is not an entrypoint.
# ---------------------------------------------------------------------------
@triton.jit
def _state_passing_decay_preload(STATE, DA, INIT, PREV, FINAL,
                                 H: tl.constexpr, NC: tl.constexpr,
                                 Q: tl.constexpr, W: tl.constexpr,
                                 HAS_INIT: tl.constexpr, WB: tl.constexpr,
                                 DC: tl.constexpr):
    bh = tl.program_id(0)
    batch = bh // H
    head = bh % H
    w = tl.program_id(1) * WB + tl.arange(0, WB)
    c = tl.arange(0, DC)
    base = (batch * H + head) * NC * Q
    decays = tl.exp(tl.load(DA + base + c * Q + Q - 1, c < NC, other=0.0))
    current = tl.full((WB,), 0, tl.float32)
    if HAS_INIT:
        current = tl.load(INIT + bh * W + w, w < W, other=0)
    for chunk in range(NC):
        plane = (batch * NC + chunk) * H + head
        tl.store(PREV + plane * W + w, current, w < W)
        decay = tl.sum(tl.where(c == chunk, decays, 0.0), axis=0)
        state = tl.load(STATE + plane * W + w, w < W, other=0)
        current = current * decay + state
    tl.store(FINAL + bh * W + w, current, w < W)

```

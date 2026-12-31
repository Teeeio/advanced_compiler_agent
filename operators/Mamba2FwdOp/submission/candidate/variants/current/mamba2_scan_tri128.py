"""Triangular Q256/128+128 scan candidate (Round 50, UNTESTED).

All baseline stages are retained unchanged: dt_optimized.preprocess_dt +
weighted_input_t128 BT128 + frozen _coupling + chunk_k128 N64 + state_passing
W2048 + new triangular scan. Only the scan is replaced.

One program processes one complete (batch, chunk, head) Q=256 plane, split
into two 128-row/column time blocks. It computes only the three causal-lower
blocks W00, W10, W11 (skipping zero W01), with K=128, P=64, N=128 fixed.
Each weight block is cast to X.dtype before its own dot; intra1 preserves the
W10*X0 then W11*X1 partial accumulation order. History uses C0/C1 [128,N128]
multiplied by the same PREV[N128,P64], then scaled by exp(DA0/DA1) and added
before storing the two contiguous Y time intervals. No v2/v3 grouping or
decay factorization is used.
"""
import os
import sys
import triton
import triton.language as tl

_HERE = os.path.dirname(os.path.abspath(__file__))
_WI = os.path.dirname(os.path.dirname(_HERE))
for _p in (_WI, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from dt_optimized import preprocess_dt
from mamba2_weighted_t128 import weighted_input_t128
from mamba2_tiled import _coupling, _state_passing
from mamba2_chunk_k128 import _chunk_states_k128


@triton.jit
def _scan_tri128(X, CB, DA, DT, Cmat, PREV, Y,
                 H: tl.constexpr, G: tl.constexpr,
                 NC: tl.constexpr, Q: tl.constexpr,
                 P: tl.constexpr, N: tl.constexpr):
    plane = tl.program_id(0)
    head = plane % H
    chunk = (plane // H) % NC
    batch = plane // (H * NC)
    group = head // (H // G)
    t0 = tl.arange(0, 128)
    t1 = 128 + tl.arange(0, 128)
    p = tl.arange(0, 64)
    n = tl.arange(0, 128)
    da_base = ((batch * H + head) * NC + chunk) * Q
    da0 = tl.load(DA + da_base + t0, t0 < Q, other=0.)
    da1 = tl.load(DA + da_base + t1, t1 < Q, other=0.)
    dt0 = tl.load(DT + da_base + t0, t0 < Q, other=0.).to(tl.float32)
    dt1 = tl.load(DT + da_base + t1, t1 < Q, other=0.).to(tl.float32)

    cb_base = ((batch * NC + chunk) * G + group) * Q
    cb00 = tl.load(CB + (cb_base + t0[:, None]) * Q + t0[None, :],
                   (t0[:, None] < Q) & (t0[None, :] < Q), other=0.).to(tl.float32)
    cb10 = tl.load(CB + (cb_base + t1[:, None]) * Q + t0[None, :],
                   (t1[:, None] < Q) & (t0[None, :] < Q), other=0.).to(tl.float32)
    cb11 = tl.load(CB + (cb_base + t1[:, None]) * Q + t1[None, :],
                   (t1[:, None] < Q) & (t1[None, :] < Q), other=0.).to(tl.float32)

    w00 = cb00 * tl.exp(tl.minimum(da0[:, None] - da0[None, :], 0.)) * dt0[None, :]
    w00 = tl.where(t0[None, :] <= t0[:, None], w00, 0.).to(X.dtype.element_ty)
    w10 = cb10 * tl.exp(tl.minimum(da1[:, None] - da0[None, :], 0.)) * dt0[None, :]
    w10 = w10.to(X.dtype.element_ty)
    w11 = cb11 * tl.exp(tl.minimum(da1[:, None] - da1[None, :], 0.)) * dt1[None, :]
    w11 = tl.where(t1[None, :] <= t1[:, None], w11, 0.).to(X.dtype.element_ty)

    x_base = (batch * NC * Q + chunk * Q) * H + head
    x0 = tl.load(X + (x_base + t0[:, None] * H) * P + p[None, :],
                 (t0[:, None] < Q) & (p[None, :] < P), other=0)
    x1 = tl.load(X + (x_base + t1[:, None] * H) * P + p[None, :],
                 (t1[:, None] < Q) & (p[None, :] < P), other=0)

    intra0 = tl.dot(w00, x0)
    intra1 = tl.dot(w10, x0)
    intra1 += tl.dot(w11, x1)

    pv = tl.load(PREV + (plane * P + p[None, :]) * N + n[:, None],
                 (p[None, :] < P) & (n[:, None] < N), other=0)
    c_base = ((batch * NC * Q + chunk * Q) * G + group) * N
    c0 = tl.load(Cmat + (c_base + t0[:, None] * G * N) + n[None, :],
                 (t0[:, None] < Q) & (n[None, :] < N), other=0)
    c1 = tl.load(Cmat + (c_base + t1[:, None] * G * N) + n[None, :],
                 (t1[:, None] < Q) & (n[None, :] < N), other=0)
    hist0 = tl.dot(c0, pv)
    hist1 = tl.dot(c1, pv)
    result0 = intra0 + hist0 * tl.exp(da0[:, None])
    result1 = intra1 + hist1 * tl.exp(da1[:, None])

    y_base = (batch * NC * Q + chunk * Q) * H + head
    tl.store(Y + (y_base + t0[:, None] * H) * P + p[None, :],
             result0, (t0[:, None] < Q) & (p[None, :] < P))
    tl.store(Y + (y_base + t1[:, None] * H) * P + p[None, :],
             result1, (t1[:, None] < Q) & (p[None, :] < P))


class Mamba2FwdOp:
    def __init__(self, chunk_size=256, dt_softplus=True):
        self.chunk_size = chunk_size
        self.dt_softplus = dt_softplus

    def __call__(self, x, dt, A, B, C, dt_bias=None, initial_states=None):
        return self.forward(x, dt, A, B, C, dt_bias, initial_states)

    def forward(self, x, dt, A, B, C, dt_bias=None, initial_states=None):
        if x.ndim != 4 or B.ndim != 4 or B.shape != C.shape:
            raise ValueError('Expected x[B,S,H,P] and B/C[B,S,G,N]')
        batch, seq, h, p = x.shape
        bb, bs, g, n = B.shape
        q = self.chunk_size
        if (bb, bs) != (batch, seq) or q != 256 or p != 64 or n != 128 or g != 1 or seq % q:
            raise ValueError('Experimental scope: Q256,P64,N128,G1 and full chunks')
        inputs = [x, dt, A, B, C] + ([] if dt_bias is None else [dt_bias]) + ([] if initial_states is None else [initial_states])
        if any(v.device != x.device or not v.is_contiguous() for v in inputs):
            raise ValueError('Contiguous inputs on one device required')
        if B.dtype != x.dtype or C.dtype != x.dtype:
            raise ValueError('X/B/C storage types must match')
        if initial_states is not None and (tuple(initial_states.shape) != (batch, h, p, n) or str(initial_states.dtype) != 'torch.float32'):
            raise ValueError('Initial states must be FP32 [B,H,P,N]')
        nc = seq // q
        stored, da = preprocess_dt(dt, A, chunk_size=q, out_dtype=x.dtype,
                                   dt_bias=dt_bias, dt_softplus=self.dt_softplus)
        wx = weighted_input_t128(x, stored, da)
        cb = x.new_empty((batch, nc, g, q, q))
        state = dt.new_empty((batch, nc, h, p, n))
        prev = x.new_empty((batch, nc, h, p, n))
        final = dt.new_empty((batch, h, p, n))
        y = dt.new_empty((batch, seq, h, p))
        opts = dict(enable_fp_fusion=False)
        _coupling[(batch * nc * g, triton.cdiv(q, 32), triton.cdiv(q, 64))](
            B, C, cb, g, nc, q, n, triton.next_power_of_2(n), **opts)
        _chunk_states_k128[(batch * nc * h, triton.cdiv(n, 64))](
            wx, B, state, h, g, nc, q, p, n, **opts)
        _state_passing[(batch * h, triton.cdiv(p * n, 2048))](state, da,
            state if initial_states is None else initial_states, prev, final,
            h, nc, q, p * n, initial_states is not None, 2048, **opts)
        _scan_tri128[(batch * nc * h,)](
            x, cb, da, stored, C, prev, y, h, g, nc, q, p, n, **opts)
        return y, final

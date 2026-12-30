"""Chunk-states reduction K32 -> K128 candidate (Round 15, UNTESTED).

Copy of frozen mamba2_tiled._chunk_states changing only the reduction K tile:
k=arange(0,128), loop range cdiv(Q,128), t=step*128+k. All other stages reuse
frozen helpers plus dt_optimized preprocessing; scan is fixed dynamic BM256/BK128
and state width 2048.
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
from weighted_input import weighted_input
from mamba2_tiled import _coupling, _state_passing, _scan


@triton.jit
def _chunk_states_k128(WX, B, STATE, H: tl.constexpr, G: tl.constexpr,
                       NC: tl.constexpr, Q: tl.constexpr,
                       P: tl.constexpr, N: tl.constexpr):
    plane = tl.program_id(0)
    head = plane % H
    chunk = (plane // H) % NC
    batch = plane // (H * NC)
    group = head // (H // G)
    p = tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    acc = tl.full((64, 64), 0, tl.float32)
    for step in range(triton.cdiv(Q, 128)):
        t = step * 128 + k
        wx = tl.load(WX + (plane * Q + t[None, :]) * P + p[:, None],
                     (t[None, :] < Q) & (p[:, None] < P), other=0)
        bv = tl.load(B + ((batch * NC * Q + chunk * Q + t[:, None]) * G + group) * N + n[None, :],
                     (t[:, None] < Q) & (n[None, :] < N), other=0)
        acc += tl.dot(wx, bv)
    tl.store(STATE + (plane * P + p[:, None]) * N + n[None, :],
             acc, (p[:, None] < P) & (n[None, :] < N))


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
        wx = weighted_input(x, stored, da)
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
        _scan[(batch * nc * h, triton.cdiv(q, 256))](
            x, cb, da, stored, C, prev, y, h, g, nc, q, p, n, 256, 128, **opts)
        return y, final

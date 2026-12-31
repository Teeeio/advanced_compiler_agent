"""Weighted-input row tile BT32 -> BT128 candidate (Round 29, UNTESTED).

Copy of the existing weighted_input wrapper/validation as local
weighted_input_t128 with fixed BT=128; it launches the exact frozen
weighted_input._weighted_input kernel directly with BP=next_power_of_2(P).
Mamba2FwdOp is copied from mamba2_chunk_k128 and only changes the weighted
call to weighted_input_t128. Chunk K128/N64, state W2048, scan BM256/BK128,
dt_optimized preprocessing, other frozen kernels and outputs are unchanged.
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
from weighted_input import _weighted_input
from mamba2_tiled import _coupling, _state_passing, _scan
from mamba2_chunk_k128 import _chunk_states_k128


def weighted_input_t128(x, dt, da):
    """Launch explicitly with fixed BT=128: x[B,S,H,P], dt/da[B,H,C,Q].

    Returns [B*C*H,Q,P]. Same dtype/layout/device validation and output
    semantics as weighted_input; block_t is fixed at 128 in this scope.
    """
    if x.ndim != 4 or dt.ndim != 4 or da.shape != dt.shape:
        raise ValueError("Expected x[B,S,H,P] and dt/da[B,H,C,Q]")
    b, s, h, p = x.shape
    db, dh, c, q = dt.shape
    if min(b, s, h, p, c, q) <= 0 or (db, dh, c*q) != (b, h, s):
        raise ValueError("Require nonempty, matching dimensions and full chunks")
    if not all(t.is_contiguous() for t in (x, dt, da)):
        raise ValueError("Contiguous inputs required")
    if not (x.device == dt.device == da.device):
        raise ValueError("Inputs must use the same device")
    if str(x.dtype) not in ("torch.float16", "torch.bfloat16"):
        raise TypeError("x must be fp16 or bf16")
    if str(dt.dtype) not in ("torch.float16", "torch.bfloat16", "torch.float32"):
        raise TypeError("dt must be fp16, bf16 or fp32")
    if str(da.dtype) != "torch.float32":
        raise TypeError("da must be fp32")
    block_t = 128
    y = x.new_empty((b*c*h, q, p))
    _weighted_input[(b*c*h, triton.cdiv(q, block_t))](
        x, dt, da, y, h, c, q, p, block_t,
        triton.next_power_of_2(p), enable_fp_fusion=False)
    return y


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
        _scan[(batch * nc * h, triton.cdiv(q, 256))](
            x, cb, da, stored, C, prev, y, h, g, nc, q, p, n, 256, 128, **opts)
        return y, final

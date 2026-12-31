"""Experimental Mamba2 OpenTile subkernel; no full-op or performance claim."""
import triton
import triton.language as tl


@triton.jit
def _preprocess_dt(DT, A, BIAS, STORED_DT, DA,
                   H: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
                   HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
                   BLOCK: tl.constexpr):
    plane = tl.program_id(0)
    c = plane % C
    h = (plane // C) % H
    b = plane // (H * C)
    t = tl.arange(0, BLOCK)
    value = tl.load(DT + ((b * C * Q + c * Q + t) * H + h),
                    t < Q, other=0).to(tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + h)
    original = value
    if SOFTPLUS:
        e = tl.exp(tl.minimum(value, 20.0))
        normal = tl.log(1.0 + e)
        # Preserve small positive values instead of log(1+e) rounding to zero.
        small = e * (1.0 + e * (-0.5 + e * (1.0 / 3.0 - e * 0.25)))
        value = tl.where(value > 20.0, value,
                         tl.where(value < -4.0, small, normal))
    value = tl.maximum(value, 0.0)
    value = tl.where(original != original, original, value)
    decay = tl.load(A + h).to(tl.float32)
    # Accumulate the FP32 value, not its rounded fp16/bf16 storage value.
    prefix = tl.cumsum(tl.where(t < Q, value * decay, 0.0), axis=0)
    out = plane * Q + t
    tl.store(STORED_DT + out, value, t < Q)
    tl.store(DA + out, prefix, t < Q)


def preprocess_dt(dt, a, *, chunk_size=256, out_dtype=None,
                  dt_bias=None, dt_softplus=True):
    """Explicit device launch for Mamba2 dt preprocessing; full chunks only."""
    if dt.ndim != 3 or a.ndim != 1:
        raise ValueError('Expected dt[B,S,H] and A[H]')
    b, s, h = dt.shape
    if chunk_size <= 0 or s % chunk_size or min(b, s, h) <= 0 or a.shape[0] != h:
        raise ValueError('Positive dimensions, full chunks, matching heads required')
    inputs = [dt, a] + ([] if dt_bias is None else [dt_bias])
    if any(str(x.dtype) != 'torch.float32' or x.device != dt.device
           or not x.is_contiguous() for x in inputs):
        raise ValueError('Preprocessing inputs must be contiguous FP32 on one device')
    if dt_bias is not None and tuple(dt_bias.shape) != (h,):
        raise ValueError('Bias must have shape [H]')
    if str(out_dtype) not in ('torch.float16', 'torch.bfloat16'):
        raise TypeError('Choose fp16 or bf16 output storage explicitly')
    c = s // chunk_size
    stored = dt.new_empty((b, h, c, chunk_size), dtype=out_dtype)
    da = dt.new_empty((b, h, c, chunk_size))
    _preprocess_dt[(b*h*c,)](dt, a, a if dt_bias is None else dt_bias,
        stored, da, h, c, chunk_size, dt_bias is not None, dt_softplus,
        triton.next_power_of_2(chunk_size), enable_fp_fusion=False)
    return stored, da


@triton.jit
def _weighted_input(X, DT, DA, Y, H: tl.constexpr, C: tl.constexpr,
                    Q: tl.constexpr, P: tl.constexpr,
                    BT: tl.constexpr, BP: tl.constexpr):
    plane = tl.program_id(0)
    b = plane // (C * H)
    c = (plane // H) % C
    h = plane % H
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    p = tl.arange(0, BP)
    row = ((b * H + h) * C + c) * Q
    last = tl.load(DA + row + Q - 1)
    a = tl.load(DA + row + t, t < Q, other=0).to(tl.float32)
    dt = tl.load(DT + row + t, t < Q, other=0).to(tl.float32)
    weight = tl.exp(tl.minimum(last - a, 0.0)) * dt
    offset = ((b * C * Q + c * Q + t[:, None]) * H + h) * P + p[None, :]
    mask = (t[:, None] < Q) & (p[None, :] < P)
    x = tl.load(X + offset, mask, other=0).to(tl.float32)
    out = (plane * Q + t[:, None]) * P + p[None, :]
    tl.store(Y + out, weight[:, None] * x, mask)


def weighted_input(x, dt, da, *, block_t=32):
    """Launch explicitly: x[B,S,H,P], transformed dt/da[B,H,C,Q].

    Returns [B*C*H,Q,P]. No segmented inputs, bias/softplus or recurrence.
    No launch, tensor allocation or Torch import occurs at module import.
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
    if block_t not in (16, 32, 64):
        raise ValueError("block_t must be 16, 32 or 64; default is unmeasured")
    y = x.new_empty((b*c*h, q, p))
    _weighted_input[(b*c*h, triton.cdiv(q, block_t))](
        x, dt, da, y, h, c, q, p, block_t,
        triton.next_power_of_2(p), enable_fp_fusion=False)
    return y

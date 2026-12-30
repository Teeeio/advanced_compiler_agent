"""Coalesced dt preprocessing candidate; same API/semantics as weighted_input.preprocess_dt."""
import triton
import triton.language as tl


@triton.jit
def _dt_prep_transpose(DT, BIAS, STORED_DT, VALS,
                       H: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
                       HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
                       BT: tl.constexpr, BH: tl.constexpr,
                       NQB: tl.constexpr):
    # One tile covers a [BT time, BH head] block. DT is [B,S,H], so head
    # (the contiguous axis) is loaded coalesced and transposed before the
    # coalesced store into the [B,H,C,Q] output layout.
    pid0 = tl.program_id(0)
    s = C * Q
    qb = pid0 % NQB
    c = (pid0 // NQB) % C
    b = pid0 // (NQB * C)
    hb = tl.program_id(1) * BH + tl.arange(0, BH)
    qb_t = qb * BT + tl.arange(0, BT)
    t = c * Q + qb_t
    value = tl.load(DT + ((b * s + t[:, None]) * H + hb[None, :]),
                    (qb_t[:, None] < Q) & (hb[None, :] < H), other=0).to(tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + hb[None, :], hb[None, :] < H, other=0)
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
    # Store the exact FP32 value for the prefix pass; the low-precision
    # storage rounding happens only on the separate STORED_DT write.
    out = ((b * H + hb[:, None]) * C + c) * Q + qb_t[None, :]
    mask = (hb[:, None] < H) & (qb_t[None, :] < Q)
    vt = tl.trans(value)
    tl.store(STORED_DT + out, vt, mask)
    tl.store(VALS + out, vt, mask)


@triton.jit
def _dt_prefix(VALS, A, DA, H: tl.constexpr, C: tl.constexpr,
               Q: tl.constexpr, BLOCK: tl.constexpr):
    plane = tl.program_id(0)
    h = (plane // C) % H
    t = tl.arange(0, BLOCK)
    # VALS is contiguous FP32 [B,H,C,Q]; the rank-1 cumsum keeps the known
    # fast gather-tree lowering.
    value = tl.load(VALS + plane * Q + t, t < Q, other=0.0)
    decay = tl.load(A + h).to(tl.float32)
    # Accumulate the FP32 value, not its rounded fp16/bf16 storage value.
    prefix = tl.cumsum(tl.where(t < Q, value * decay, 0.0), axis=0)
    tl.store(DA + plane * Q + t, prefix, t < Q)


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
    vals = dt.new_empty((b, h, c, chunk_size))
    bt = 32
    bh = 64
    nqb = triton.cdiv(chunk_size, bt)
    opts = dict(enable_fp_fusion=False)
    _dt_prep_transpose[(b * c * nqb, triton.cdiv(h, bh))](
        dt, a if dt_bias is None else dt_bias, stored, vals,
        h, c, chunk_size, dt_bias is not None, dt_softplus,
        bt, bh, nqb, **opts)
    _dt_prefix[(b * h * c,)](
        vals, a, da, h, c, chunk_size,
        triton.next_power_of_2(chunk_size), **opts)
    return stored, da

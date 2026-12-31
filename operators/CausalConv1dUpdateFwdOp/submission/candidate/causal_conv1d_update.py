"""OpenTileIR/Triton implementation of CausalConv1dUpdateFwdOp (candidate v2).

One decode step of a causal depthwise convolution (W = 4, SiLU):

    output[b, d] = SiLU(bias[d] + sum_{k<3} weight[d, k] * conv_state[b, d, k]
                        + weight[d, 3] * x[b, d])
    conv_state[b, d] <- (conv_state[b, d, 1], conv_state[b, d, 2], x[b, d])

Products accumulate in float32; the output rounds once to the input dtype and
the advanced state copies the input values unchanged.  The official four cases
use W=4, SiLU, B in {1, 64, 256}, D in {5376, 8192}, bfloat16/float16 and an
optional bias.

Layout problem and the v2 approach
----------------------------------
``conv_state`` is ``[B, D, 3]``: the three taps of a channel are three
*contiguous* elements (row pitch 3 elements = 6 bytes, not 32-byte aligned).
On this OpenTile build:

* a 1-D stride-3 load/store is scalarised (the v1 pilot candidate, 0.333% MBU);
* a 2-D tile whose last dim is 3 triggers OpenTileAS' ``require_aligned_rows``
  row-pad machinery: a *vector consumer* of the row-padded tile fails with
  ``cannot row-pad this storage group without a layout conversion`` when the
  tile is a reshape of a contiguous load, and elementwise / reduce work on the
  row-padded layout is ~5x slower (16 elements per 3-element row);
* ``tl.trans`` is the one op that breaks the load/reshape shape propagation.

v2 therefore loads the state as a dense ``[C, 3]`` row-padded 2-D tile and
immediately transposes it to ``[3, C]``; the three taps are then consecutive
*rows* of that tile and are extracted with Ascend's ``extract_slice`` (a free
view, the same trick the team's PagedKVCacheWrite candidate uses).  The weight
is loaded as a dense ``[C, 4]`` tile, transposed to ``[4, C]`` and its four
taps are extracted the same way.  All arithmetic then runs on contiguous
``[C]`` vectors (fp32 accumulate, SiLU, one rounding), which is fast.  The new
state ``(s1, s2, x)`` is assembled as a ``[3, C]`` tensor, transposed back to
``[C, 3]`` and written in place.

C is chosen at run time as the largest "nice" divisor of D (multiple of 128
when possible) so that the grid has at least 32 programs; large C amortises the
per-program DMA, small C (b=1) exposes enough parallelism.  D not divisible by
any candidate falls back to the stride-3 kernel of the v1 pilot.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.ascend.extension import extract_slice

# Largest first.  C is always a divisor of D; multiples of 128 are preferred
# (they keep the vector tiles aligned), and C > 1536 was measured to be worse.
_CANDIDATES = (1536, 1344, 1024, 896, 768, 672, 512, 448, 384, 256, 224, 192,
               128, 112, 96, 64, 48, 32, 16)
_MIN_BLOCKS = 32


@triton.jit
def _causal_conv1d_update_kernel(
    x_ptr, weight_ptr, state_ptr, bias_ptr, out_ptr,
    D: tl.constexpr, N_D: tl.constexpr, C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N_D
    db = pid % N_D
    row = b.to(tl.int64) * D
    c = tl.arange(0, C)
    t3 = tl.arange(0, 3)
    t4 = tl.arange(0, 4)
    off = db * C + c
    base = (row + off) * 3

    # state [C, 3] -> [3, C]; taps are rows, extracted as free views.
    st = tl.load(state_ptr + base[:, None] + t3[None, :])
    stt = tl.trans(st)
    s0 = tl.reshape(extract_slice(stt, [0, 0], [1, C], [1, 1]), (C,))
    s1 = tl.reshape(extract_slice(stt, [1, 0], [1, C], [1, 1]), (C,))
    s2 = tl.reshape(extract_slice(stt, [2, 0], [1, C], [1, 1]), (C,))

    # weight [C, 4] -> [4, C]; taps are rows.
    w = tl.load(weight_ptr + off[:, None] * 4 + t4[None, :])
    wt = tl.trans(w)
    w0 = tl.reshape(extract_slice(wt, [0, 0], [1, C], [1, 1]), (C,))
    w1 = tl.reshape(extract_slice(wt, [1, 0], [1, C], [1, 1]), (C,))
    w2 = tl.reshape(extract_slice(wt, [2, 0], [1, C], [1, 1]), (C,))
    w3 = tl.reshape(extract_slice(wt, [3, 0], [1, C], [1, 1]), (C,))

    x = tl.load(x_ptr + row + off)
    acc = (s0.to(tl.float32) * w0.to(tl.float32)
           + s1.to(tl.float32) * w1.to(tl.float32)
           + s2.to(tl.float32) * w2.to(tl.float32)
           + x.to(tl.float32) * w3.to(tl.float32))
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + off).to(tl.float32)
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + row + off, y.to(x.dtype))

    # advance the window; the surviving tokens keep their original bits.
    ns3 = tl.where(t3[:, None] == 0, s1[None, :],
                   tl.where(t3[:, None] == 1, s2[None, :], x[None, :]))
    ns = tl.trans(ns3)
    tl.store(state_ptr + base[:, None] + t3[None, :], ns)


@triton.jit
def _causal_conv1d_update_generic(
    x_ptr, weight_ptr, state_ptr, bias_ptr, out_ptr,
    D, N_D, BLOCK_D: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Masked 1-D stride-3 kernel (v1 pilot) for D without a candidate divisor."""
    pid = tl.program_id(0)
    b = pid // N_D
    db = pid % N_D
    offs = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    row = b.to(tl.int64) * D
    x = tl.load(x_ptr + row + offs, mask=mask, other=0.0)
    sb = (row + offs) * 3
    s0 = tl.load(state_ptr + sb, mask=mask, other=0.0)
    s1 = tl.load(state_ptr + sb + 1, mask=mask, other=0.0)
    s2 = tl.load(state_ptr + sb + 2, mask=mask, other=0.0)
    wb = offs * 4
    w0 = tl.load(weight_ptr + wb, mask=mask, other=0.0)
    w1 = tl.load(weight_ptr + wb + 1, mask=mask, other=0.0)
    w2 = tl.load(weight_ptr + wb + 2, mask=mask, other=0.0)
    w3 = tl.load(weight_ptr + wb + 3, mask=mask, other=0.0)
    acc = (w0.to(tl.float32) * s0.to(tl.float32)
           + w1.to(tl.float32) * s1.to(tl.float32)
           + w2.to(tl.float32) * s2.to(tl.float32)
           + w3.to(tl.float32) * x.to(tl.float32))
    if HAS_BIAS:
        acc = acc + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + row + offs, y.to(x.dtype), mask=mask)
    tl.store(state_ptr + sb, s1, mask=mask)
    tl.store(state_ptr + sb + 1, s2, mask=mask)
    tl.store(state_ptr + sb + 2, x, mask=mask)


def _pick_c(block, dim):
    for c in _CANDIDATES:
        if c <= dim and dim % c == 0 and block * (dim // c) >= _MIN_BLOCKS:
            return c
    for c in _CANDIDATES:
        if c <= dim and dim % c == 0:
            return c
    return None


def causal_conv1d_update(x, weight, conv_state, bias=None):
    """Advance ``conv_state`` in place and return the SiLU convolved token."""
    x = x.contiguous()
    weight = weight.contiguous()
    conv_state = conv_state.contiguous()
    assert weight.shape[1] == 4, "this kernel implements W = 4"
    B, D = x.shape
    out = torch.empty_like(x)
    has_bias = bias is not None
    if has_bias:
        bias = bias.contiguous()
    else:
        bias = x  # never read when HAS_BIAS is false
    c = _pick_c(B, D)
    if c is not None:
        n_d = D // c
        _causal_conv1d_update_kernel[(B * n_d,)](
            x, weight, conv_state, bias, out,
            D=D, N_D=n_d, C=c, HAS_BIAS=has_bias,
            num_warps=4, compile_mode="simd",
        )
        return out
    block = 128
    n_d = triton.cdiv(D, block)
    _causal_conv1d_update_generic[(B * n_d,)](
        x, weight, conv_state, bias, out,
        D=D, N_D=n_d, BLOCK_D=block, HAS_BIAS=has_bias,
        num_warps=4,
    )
    return out

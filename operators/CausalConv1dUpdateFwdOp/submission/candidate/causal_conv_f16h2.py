"""Env-gated pair-packed fp16 pass for ``CausalConv1dUpdateFwdOp`` (Ascend 950).

The bf16 pair-packed program (v13, ``causal_conv._update_banded_pair``) reads the state
through an int32 view: a lane owns a channel *pair*, whose six taps are three 4-byte
aligned words, and a bfloat16 unpacks to its float32 with a shift because it is the top
half of the float32.  An earlier fp16 port (``causal_conv_f16pair.py``) used
``reinterpret(uint16, float16)`` for the halves; that is a 16-bit bit-pun, which the
toolchain lowers to an address-taken 16-bit local on the UB stack, and the pass got 3.3x
slower than the scalar program.

This program keeps the same word layout and the same arithmetic order as the shipped
scalar pass (v9: history taps, token, bias, SiLU, one rounding), and does every fp16
conversion in a 32-bit container instead:

  * widen:   ``T.reinterpret(word, "float16x2")`` -> ``T.extract_lane`` -> ``T.cast``.
    The bit-pun is a 32-bit (``uint1`` half2) local, 32-bit ops stay in registers; the
    two halves convert with the hardware half->float conversion.
  * narrow:  the two float32 accumulators become one ``float16x2`` with
    ``T.cast(T.float32x2(a, b), "float16x2")`` (``__float22half2_rn``, round to nearest
    even, the same rounding as the scalar ``(half)`` cast) and are stored as one int32.
  * state:   the advanced words are rebuilt from the raw words with shifts and masks, so
    no value crosses the 16-bit type boundary anywhere in the program.

Measured on qwen3-next-decode-b64-float16 (B=64, D=8192, read-flush, card 4): the
kernel 13.45 us (v9, its pass ~6.9 us) -> 7.64 us at four rows (8.52 at eight; sixteen
does not fit the UB budget); the generated SimtVF body has no 16-bit local (the old port
had 16 ``*(half *)(&v)`` and 2 ``*(uint16_t *)(&v)`` a pair-row).  MBU 41.28 -> 74.50%
(one A/B/A window; see ``work/perf/ops/full/09-CausalConv1dUpdateFwdOp.md``).
Bit-identical to the shipped v9 program on y and state (11 shapes, plus the delegated
shapes and the unaligned-state fallback).

Not wired by default: the gate ``TILEOPS_VECA_CAUSALCONV_F16H2=1`` registers
``AscendCausalConv1dUpdateF16H2Kernel`` from ``kernels/ascend/__init__.py``; every call
this image does not serve (bf16, other widths/dims, unaligned buffers) goes to the
small-batch image when it is enabled, else to the shipped kernel, unchanged.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import CausalConv1dUpdateFwdInterface

from . import causal_conv as _base

_LOW = 65535
_HIGH = 4294901760  # 0xFFFF0000: the odd element of a packed word


@functools.lru_cache(maxsize=64)
def _update_banded_pair_f16h2(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
):
    """Pair-packed banded fp16 program: three int32 words a channel pair, half2 unpacks.

    Mirrors ``causal_conv._update_banded_pair`` (the bf16 v13 program) in transfers, grid,
    buffering and aliases; the storage dtype is float16 and every conversion goes through
    a 32-bit ``float16x2`` container (see the module docstring).
    """
    rows = T.dynamic("rows")
    low = T.uint32(_LOW)
    high = T.uint32(_HIGH)
    half = channels // 2
    step_rows = tuple(range(rows_per_step))

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim // 2), "int32"),
        W: T.Tensor((dim * width // 2,), "int32"),
        State: T.Tensor((rows, dim * (width - 1) // 2), "int32"),
        Bias: T.Tensor((dim // 2,), "int32"),
        Y: T.Tensor((rows, dim // 2), "int32"),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((rows_per_step, channels // 2), "int32")
            y_ub = x_ub
            st_ub = T.alloc_shared((rows_per_step, half * (width - 1)), "int32")
            so_ub = st_ub
            T.annotate_buffer_versions({x_ub: stages, st_ub: stages})
            w_ub = T.alloc_shared((channels * width // 2,), "int32")
            b_ub = T.alloc_shared((channels // 2,), "int32")
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            if channel < dim:
                T.copy(
                    W[channel * width // 2 : (channel + count) * width // 2],
                    w_ub[: count * width // 2],
                )
                if bias:
                    T.copy(Bias[channel // 2 : (channel + count) // 2], b_ub[: count // 2])
            row_groups = T.ceildiv(rows, rows_per_step)
            for step in T.Pipelined(T.ceildiv(row_groups, row_blocks), num_stages=stages):
                first_group = step * row_blocks + band
                if first_group < row_groups and channel < dim:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel // 2 : (channel + count) // 2],
                        x_ub[:count_rows, : count // 2],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                        ],
                        st_ub[:count_rows, : count * (width - 1) // 2],
                    )
                    if not ablate:
                        with T.SimtVF(threads=threads):
                            for j in T.Parallel(half):
                                if j < count // 2:
                                    wv = T.alloc_local((2 * width,), "float32")
                                    bv = T.alloc_local((2,), "float32")
                                    ww = T.alloc_local((2 * width // 2,), "uint32")
                                    bb = T.alloc_local((1,), "uint32")
                                    tok = T.alloc_local((2,), "float32")
                                    tap = T.alloc_local((2 * (width - 1),), "float32")
                                    acc = T.alloc_local((2,), "float32")
                                    xw = T.alloc_local((1,), "uint32")
                                    sw = T.alloc_local((width - 1,), "uint32")
                                    # Two fp16 weights a word, low half first: element
                                    # 2k is the low half of word k // 2.  The bit-pun is
                                    # to a 32-bit float16x2 (register), never to a half.
                                    for m in range(2 * width // 2):
                                        ww[m] = T.reinterpret(
                                            w_ub[j * (2 * width // 2) + m], "uint32"
                                        )
                                        wv[2 * m] = T.cast(
                                            T.extract_lane(
                                                T.reinterpret(ww[m], "float16x2"), 0
                                            ),
                                            "float32",
                                        )
                                        wv[2 * m + 1] = T.cast(
                                            T.extract_lane(
                                                T.reinterpret(ww[m], "float16x2"), 1
                                            ),
                                            "float32",
                                        )
                                    if bias:
                                        bb[0] = T.reinterpret(b_ub[j], "uint32")
                                        bv[0] = T.cast(
                                            T.extract_lane(
                                                T.reinterpret(bb[0], "float16x2"), 0
                                            ),
                                            "float32",
                                        )
                                        bv[1] = T.cast(
                                            T.extract_lane(
                                                T.reinterpret(bb[0], "float16x2"), 1
                                            ),
                                            "float32",
                                        )
                                    else:
                                        bv[0] = T.cast(0, "float32")
                                        bv[1] = T.cast(0, "float32")
                                    for i in step_rows:
                                        if i < count_rows:
                                            xw[0] = T.reinterpret(x_ub[i, j], "uint32")
                                            tok[0] = T.cast(
                                                T.extract_lane(
                                                    T.reinterpret(xw[0], "float16x2"), 0
                                                ),
                                                "float32",
                                            )
                                            tok[1] = T.cast(
                                                T.extract_lane(
                                                    T.reinterpret(xw[0], "float16x2"), 1
                                                ),
                                                "float32",
                                            )
                                            # Three words hold the pair's six taps:
                                            # (s0, s1) (s2, t0) (t1, t2) from element 6j.
                                            for k in T.unroll(width - 1):
                                                sw[k] = T.reinterpret(
                                                    st_ub[i, j * (width - 1) + k], "uint32"
                                                )
                                                tap[2 * k] = T.cast(
                                                    T.extract_lane(
                                                        T.reinterpret(sw[k], "float16x2"),
                                                        0,
                                                    ),
                                                    "float32",
                                                )
                                                tap[2 * k + 1] = T.cast(
                                                    T.extract_lane(
                                                        T.reinterpret(sw[k], "float16x2"),
                                                        1,
                                                    ),
                                                    "float32",
                                                )
                                            # v9's order: history taps, token product,
                                            # bias, SiLU, then one rounding.
                                            acc[0] = T.cast(0, "float32")
                                            acc[1] = T.cast(0, "float32")
                                            for k in T.unroll(width - 1):
                                                acc[0] = acc[0] + tap[k] * wv[k]
                                                acc[1] = (
                                                    acc[1] + tap[width - 1 + k] * wv[width + k]
                                                )
                                            acc[0] = acc[0] + tok[0] * wv[width - 1]
                                            acc[1] = acc[1] + tok[1] * wv[2 * width - 1]
                                            if bias:
                                                acc[0] = acc[0] + bv[0]
                                                acc[1] = acc[1] + bv[1]
                                            if silu:
                                                acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                                acc[1] = acc[1] / (1 + T.exp(-acc[1]))
                                            # One result word: channel 2j in the low
                                            # half, channel 2j+1 in the high half.
                                            y_ub[i, j] = T.reinterpret(
                                                T.cast(
                                                    T.float32x2(acc[0], acc[1]), "float16x2"
                                                ),
                                                "int32",
                                            )
                                            # Advance the shift register from the raw
                                            # words: even channel (s1, s2, token), odd
                                            # channel (t0, t1, token); word 0 is
                                            # (even0, even1), word 1 (even2, odd0),
                                            # word 2 (odd1, odd2).
                                            so_ub[i, j * (width - 1) + 0] = T.reinterpret(
                                                (sw[0] >> 16) | ((sw[1] & low) << 16),
                                                "int32",
                                            )
                                            so_ub[i, j * (width - 1) + 1] = T.reinterpret(
                                                (xw[0] & low) | ((sw[2] & low) << 16),
                                                "int32",
                                            )
                                            so_ub[i, j * (width - 1) + 2] = T.reinterpret(
                                                (sw[2] >> 16) | (xw[0] & high),
                                                "int32",
                                            )
                    T.copy(
                        y_ub[:count_rows, : count // 2],
                        Y[first : first + count_rows, channel // 2 : (channel + count) // 2],
                    )
                    T.copy(
                        so_ub[:count_rows, : count * (width - 1) // 2],
                        State[
                            first : first + count_rows,
                            channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


def _band(dim):
    """The channel band and group count the shipped constructor picks for *dim*."""
    channels = _base._UPDATE_BAND_CHANNELS
    needed = -(-dim // _base._UPDATE_BAND_CHANNEL_GROUPS)
    if needed > channels:
        channels = -(-needed // _base._DMA_ELEMS_16BIT) * _base._DMA_ELEMS_16BIT
    return channels, _base._UPDATE_BAND_CHANNEL_GROUPS


class AscendCausalConv1dUpdateF16H2Kernel(Kernel, CausalConv1dUpdateFwdInterface):
    """The fp16 pair-packed pass with float16x2 (32-bit) conversions.

    Serves aligned float16 calls of width 4 whose dim is 16-aligned; every other call
    delegates to the shipped kernel unchanged, so this image only changes the fp16 pass.
    The step is four rows: the fp16 pair pass measured 7.64 us at four rows against 8.52
    at eight on the qwen3 case (the batch-fitted tall step is a bf16 transfer win; this
    pass is the wall at eight), and the ub budget cap still applies to wide bands.
    """

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        self.dim = call.dim
        self.width = call.width
        self._dtype = dtype
        self._bias = call.has_bias
        self._silu = call.silu
        self._call = call
        self._history_width = call.dim * (call.width - 1)
        self._ablate = os.environ.get("TILEOPS_VECA_CC_ABLATE", "") == "1"
        self._stages = int(os.environ.get("TILEOPS_VECA_CC_STAGES", _base._UPDATE_STAGES))
        self._eligible = (
            call.width == 4
            and call.dim % _base._DMA_ELEMS_16BIT == 0
            and call.dim % 2 == 0
            and dtype == "float16"
        )
        self._plain = None
        # Static 64-row fp16 image (batch 64 only); off by default.  When on and the call
        # is the static image's shape, the r64 s64 path is served by
        # ``causal_conv_f16h2_static``; every other call keeps the program below.
        self._f16static = os.environ.get(
            "TILEOPS_VECA_CAUSALCONV_F16H2_STATIC", "1"
        ).strip().lower() not in ("", "0")
        self._static = None
        # The fallback for calls this image does not serve is the small-batch image (whose
        # bf16 width-4 step height is batch-fitted) when it is enabled, else the shipped
        # kernel -- so enabling this gate cannot change any call that is not fp16.
        self._fallback_small = os.environ.get(
            "TILEOPS_VECA_CAUSALCONV_SMALL", "1"
        ).strip().lower() not in ("", "0")
        if self._eligible:
            self._channels, self._groups = _band(call.dim)
            self._row_blocks = _base._UPDATE_BAND_ROW_BLOCKS
            # A lane per channel pair; the band's taps and bias are read once a step.
            self._threads = min(1024, -(-(self._channels // 2) // 32) * 32)
            self._rows = int(
                os.environ.get("TILEOPS_VECA_CC_F16ROWS", _base._UPDATE_PASS_ROWS)
            )
            cap = max(
                1,
                (_base._UPDATE_UB_BUDGET - self._channels * (4 + 1) * 2)
                // (self._channels * 2 * _base._UPDATE_PASS_ROWS * self._stages),
            )
            self._rows = max(1, min(self._rows, cap))
        self._bias_t = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias_t if bias is None else bias
        if (
            not self._eligible
            or x.data_ptr() % _base._DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _base._DMA_ALIGN_BYTES
            or weight.data_ptr() % _base._DMA_ALIGN_BYTES
            or bias.data_ptr() % _base._DMA_ALIGN_BYTES
        ):
            if self._plain is None:
                if self._fallback_small:
                    from . import causal_conv_small as _small

                    self._plain = _small.AscendCausalConv1dUpdateSmallKernel(self._call)
                else:
                    self._plain = _base.AscendCausalConv1dUpdateKernel(self._call)
            return self._plain(x, weight, conv_state, bias)
        rows = conv_state.shape[0]
        if self._f16static and rows == 64:
            if self._static is None:
                from . import causal_conv_f16h2_static as _f16static

                self._static = _f16static.AscendCausalConv1dUpdateF16H2StaticKernel(
                    self._call
                )
            if self._static.serves(rows):
                return self._static(x, weight, conv_state, bias)
        run = _update_banded_pair_f16h2(
            self.dim,
            4,
            self._dtype,
            self._bias,
            self._silu,
            self._channels,
            self._groups,
            self._row_blocks,
            self._rows,
            self._threads,
            self._stages,
            self._ablate,
        )
        return (
            run(
                x.view(torch.int32),
                weight.view(-1).view(torch.int32),
                conv_state.view(rows, self._history_width).view(torch.int32),
                bias.view(torch.int32),
            )
            .view(x.dtype)
            .view_as(x)
        )

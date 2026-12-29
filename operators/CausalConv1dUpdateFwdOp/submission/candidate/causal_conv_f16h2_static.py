"""Env-gated static 64-row image for the fp16 pair pass (Ascend 950, dav-3510).

The fp16 pair pass (``causal_conv_f16h2``) is compiled with a dynamic ``rows`` and a
``T.Pipelined`` row loop: every copy bound and every row body carries a runtime guard,
the double-buffer version counter is passed into the SimtVF and folded into every UB
address, and each unpacked 32-bit word pays two scalar half->float conversions.

This image serves only the shape it is built for -- an aligned float16 width-4 call with
batch 64 -- and compiles the 64 rows as a constant: the step loop, the guards, the
``min`` bounds and the version counter disappear, and every word is unpacked with the
hardware packed ``float16x2 -> float32x2`` conversion (``__half22float2``) before the
same per-element arithmetic, in the same order as ``causal_conv_f16h2`` (history taps,
token, bias, SiLU, one rounding).  The state advance keeps the raw-word shift/mask form
of the fp16 pass, so no value crosses the 16-bit boundary in either direction.  The
result is bit-identical to the fp16 pass on y and state.

The row/band split stays a parameter so the transfer shape can be traded: a channel
band of ``channels`` rows is shared by ``row_blocks`` blocks, and each block walks
``64 // (row_blocks * rows_per_step)`` steps of ``rows_per_step`` rows.  A wider band
(fewer channel groups) duplicates the weight/bias load across the band's row blocks;
a narrower band cuts that duplication but makes the per-row bursts smaller and the
steps more numerous.

Gate: ``TILEOPS_VECA_CAUSALCONV_F16H2_STATIC`` (default 0) is read by
``causal_conv_f16h2.AscendCausalConv1dUpdateF16H2Kernel.forward``, which routes the
aligned batch-64 call here when on; every other call keeps the fp16 pass exactly as it
was.  ``TILEOPS_VECA_CC_F16STATIC`` = ``"groups:row_blocks:rows_per_step"`` overrides
the split for experiments.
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
_ROWS = 64
_DEFAULT_SPLIT = "7:8:4"


def _resolve_split(dim):
    """(channel_groups, row_blocks, rows_per_step, channels, threads) or None.

    The env override picks the split; the default is the shipped 7 bands x 8 row blocks
    at four rows a step.  A split is only valid when its bands cover ``dim`` with every
    band non-empty (so the static program needs no band guard) and when the band's
    thread count fits the 1024-thread cap.
    """
    raw = os.environ.get("TILEOPS_VECA_CC_F16STATIC", "") or _DEFAULT_SPLIT
    try:
        groups, row_blocks, rows_per_step = (int(x) for x in raw.split(":"))
    except ValueError:
        return None
    if groups < 1 or row_blocks < 1 or rows_per_step < 1:
        return None
    if _ROWS % (row_blocks * rows_per_step):
        return None
    # Band width: dim split into `groups` bands, rounded up to the 32-byte DMA block.
    channels = -(-dim // groups)
    channels = -(-channels // _base._DMA_ELEMS_16BIT) * _base._DMA_ELEMS_16BIT
    if channels % 2 or (groups - 1) * channels >= dim:
        return None
    # One lane per channel pair and a UB footprint of 74 bytes a channel (two step
    # buffers, the band's weights and its bias); refuse shapes that would overflow.
    if channels // 2 > 1024 or 74 * channels > _base._UPDATE_UB_BUDGET:
        return None
    threads = min(1024, -(-(channels // 2) // 32) * 32)
    return groups, row_blocks, rows_per_step, channels, threads


@functools.lru_cache(maxsize=64)
def _update_banded_pair_f16h2_static(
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
    ablate=False,
):
    """Static 64-row fp16 pair program with float16x2 packed unpack."""
    rows = _ROWS
    n_steps = rows // (row_blocks * rows_per_step)
    half = channels // 2
    step_rows = tuple(range(rows_per_step))
    step_ids = tuple(range(n_steps))
    low = T.uint32(_LOW)
    high = T.uint32(_HIGH)
    interleave = os.environ.get("TILEOPS_VECA_CC_F16ORD", "lf") == "il"

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim // 2), "int32"),
        W: T.Tensor((dim * width // 2,), "int32"),
        State: T.Tensor((rows, dim * (width - 1) // 2), "int32"),
        Bias: T.Tensor((dim // 2,), "int32"),
        Y: T.Tensor((rows, dim // 2), "int32"),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((n_steps, rows_per_step, channels // 2), "int32")
            y_ub = x_ub
            st_ub = T.alloc_shared((n_steps, rows_per_step, half * (width - 1)), "int32")
            so_ub = st_ub
            w_ub = T.alloc_shared((channels * width // 2,), "int32")
            b_ub = T.alloc_shared((channels // 2,), "int32")
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            # Every band is non-empty for a valid split, so no band guard is needed.
            T.copy(
                W[channel * width // 2 : (channel + count) * width // 2],
                w_ub[: count * width // 2],
            )
            if bias:
                T.copy(Bias[channel // 2 : (channel + count) // 2], b_ub[: count // 2])
            # All steps' loads are issued first: the auto-scheduler keeps them per buffer,
            # so the next step's load overlaps the previous step's SimtVF and stores.
            for s in step_ids:
                first = (s * row_blocks + band) * rows_per_step
                T.copy(
                    X[first : first + rows_per_step, channel // 2 : (channel + count) // 2],
                    x_ub[s, :, : count // 2],
                )
                T.copy(
                    State[
                        first : first + rows_per_step,
                        channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                    ],
                    st_ub[s, :, : count * (width - 1) // 2],
                )
            if not ablate:
                for s in step_ids:
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(half):
                            if j < count // 2:
                                wv = T.alloc_local((2 * width,), "float32")
                                bv = T.alloc_local((2,), "float32")
                                tok = T.alloc_local((2,), "float32")
                                tap = T.alloc_local((2 * (width - 1),), "float32")
                                acc = T.alloc_local((2,), "float32")
                                xw = T.alloc_local((1,), "uint32")
                                sw = T.alloc_local((width - 1,), "uint32")
                                w2 = T.alloc_local((2 * width // 2,), "float32x2")
                                b2 = T.alloc_local((1,), "float32x2")
                                x2 = T.alloc_local((1,), "float32x2")
                                s2 = T.alloc_local((width - 1,), "float32x2")
                                # Hardware packed half2 -> float2, one instruction a word.
                                for m in range(2 * width // 2):
                                    w2[m] = T.cast(
                                        T.reinterpret(
                                            w_ub[j * (2 * width // 2) + m], "float16x2"
                                        ),
                                        "float32x2",
                                    )
                                    wv[2 * m] = T.extract_lane(w2[m], 0)
                                    wv[2 * m + 1] = T.extract_lane(w2[m], 1)
                                if bias:
                                    b2[0] = T.cast(
                                        T.reinterpret(b_ub[j], "float16x2"), "float32x2"
                                    )
                                    bv[0] = T.extract_lane(b2[0], 0)
                                    bv[1] = T.extract_lane(b2[0], 1)
                                else:
                                    bv[0] = T.cast(0, "float32")
                                    bv[1] = T.cast(0, "float32")
                                for i in step_rows:
                                    xw[0] = T.reinterpret(x_ub[s, i, j], "uint32")
                                    x2[0] = T.cast(
                                        T.reinterpret(xw[0], "float16x2"), "float32x2"
                                    )
                                    tok[0] = T.extract_lane(x2[0], 0)
                                    tok[1] = T.extract_lane(x2[0], 1)
                                    for k in T.unroll(width - 1):
                                        sw[k] = T.reinterpret(
                                            st_ub[s, i, j * (width - 1) + k], "uint32"
                                        )
                                        s2[k] = T.cast(
                                            T.reinterpret(sw[k], "float16x2"), "float32x2"
                                        )
                                        tap[2 * k] = T.extract_lane(s2[k], 0)
                                        tap[2 * k + 1] = T.extract_lane(s2[k], 1)
                                    # Same arithmetic order as the fp16 pair pass:
                                    # history taps, token, bias, SiLU, one rounding.
                                    acc[0] = T.cast(0, "float32")
                                    acc[1] = T.cast(0, "float32")
                                    for k in T.unroll(width - 1):
                                        acc[0] = acc[0] + tap[k] * wv[k]
                                        acc[1] = acc[1] + tap[width - 1 + k] * wv[width + k]
                                    acc[0] = acc[0] + tok[0] * wv[width - 1]
                                    acc[1] = acc[1] + tok[1] * wv[2 * width - 1]
                                    if bias:
                                        acc[0] = acc[0] + bv[0]
                                        acc[1] = acc[1] + bv[1]
                                    if silu:
                                        acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                        acc[1] = acc[1] / (1 + T.exp(-acc[1]))
                                    y_ub[s, i, j] = T.reinterpret(
                                        T.cast(
                                            T.float32x2(acc[0], acc[1]), "float16x2"
                                        ),
                                        "int32",
                                    )
                                    # Advance the shift register from the raw words, as
                                    # the fp16 pass does: word 0 (s1,s2), word 1
                                    # (token, t1), word 2 (t2, token).
                                    so_ub[s, i, j * (width - 1) + 0] = T.reinterpret(
                                        (sw[0] >> 16) | ((sw[1] & low) << 16),
                                        "int32",
                                    )
                                    so_ub[s, i, j * (width - 1) + 1] = T.reinterpret(
                                        (xw[0] & low) | ((sw[2] & low) << 16),
                                        "int32",
                                    )
                                    so_ub[s, i, j * (width - 1) + 2] = T.reinterpret(
                                        (sw[2] >> 16) | (xw[0] & high),
                                        "int32",
                                    )
                    if interleave:
                        first = (s * row_blocks + band) * rows_per_step
                        T.copy(
                            y_ub[s, :, : count // 2],
                            Y[
                                first : first + rows_per_step,
                                channel // 2 : (channel + count) // 2,
                            ],
                        )
                        T.copy(
                            so_ub[s, :, : count * (width - 1) // 2],
                            State[
                                first : first + rows_per_step,
                                channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                            ],
                        )
            if not interleave:
                for s in step_ids:
                    first = (s * row_blocks + band) * rows_per_step
                    T.copy(
                        y_ub[s, :, : count // 2],
                        Y[first : first + rows_per_step, channel // 2 : (channel + count) // 2],
                    )
                    T.copy(
                        so_ub[s, :, : count * (width - 1) // 2],
                        State[
                            first : first + rows_per_step,
                            channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendCausalConv1dUpdateF16H2StaticKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Static 64-row fp16 image; everything it does not serve delegates to the fp16 pass."""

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
        self._split = _resolve_split(call.dim) if self._eligible_shape(call, dtype) else None
        self._plain = None
        self._bias_t = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    @staticmethod
    def _eligible_shape(call, dtype):
        return (
            call.width == 4
            and call.dim % _base._DMA_ELEMS_16BIT == 0
            and call.dim % 2 == 0
            and dtype == "float16"
        )

    def serves(self, rows):
        return self._split is not None and rows == _ROWS

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias_t if bias is None else bias
        rows = conv_state.shape[0]
        if (
            not self.serves(rows)
            or x.data_ptr() % _base._DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _base._DMA_ALIGN_BYTES
            or weight.data_ptr() % _base._DMA_ALIGN_BYTES
            or bias.data_ptr() % _base._DMA_ALIGN_BYTES
        ):
            if self._plain is None:
                from . import causal_conv_f16h2 as _f16

                self._plain = _f16.AscendCausalConv1dUpdateF16H2Kernel(self._call)
            return self._plain(x, weight, conv_state, bias)
        groups, row_blocks, rows_per_step, channels, threads = self._split
        run = _update_banded_pair_f16h2_static(
            self.dim,
            4,
            self._dtype,
            self._bias,
            self._silu,
            channels,
            groups,
            row_blocks,
            rows_per_step,
            threads,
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

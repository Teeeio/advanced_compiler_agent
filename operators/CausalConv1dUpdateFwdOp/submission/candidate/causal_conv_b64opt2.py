"""Env-gated 2-step static b64 image for the bf16 pair pass (experiment).

Same 64-row static bf16 program as ``causal_conv_b64opt`` (bfloat16x2 packed conversions,
no dynamic rows/guards/version counter) but staged as two 4-row steps with two buffer
sets, so the first step's SimtVF / stores can overlap the second step's loads.  Served
only for the aligned bf16 width-4 batch-64 split; selected with
``TILEOPS_VECA_CAUSALCONV_B64_OPT=2`` from ``causal_conv_small`` (default 1 keeps the
single-step image).
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import CausalConv1dUpdateFwdInterface

from . import causal_conv as _base

_ROWS = 64


@functools.lru_cache(maxsize=64)
def _update_banded_pair_bf16x2_2step(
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
    rows = _ROWS
    n_steps = rows // (row_blocks * rows_per_step)
    half = channels // 2
    step_rows = tuple(range(rows_per_step))
    step_ids = tuple(range(n_steps))
    interleave = os.environ.get("TILEOPS_VECA_CC_B64ORD", "lf") == "il"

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
            T.copy(
                W[channel * width // 2 : (channel + count) * width // 2],
                w_ub[: count * width // 2],
            )
            if bias:
                T.copy(Bias[channel // 2 : (channel + count) // 2], b_ub[: count // 2])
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
            for s in step_ids:
                if not ablate:
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(half):
                            if j < count // 2:
                                wv = T.alloc_local((2 * width,), "float32")
                                bv = T.alloc_local((2,), "float32")
                                tok = T.alloc_local((2,), "float32")
                                tap = T.alloc_local((2 * (width - 1),), "float32")
                                acc = T.alloc_local((2,), "float32")
                                w2 = T.alloc_local((2 * width // 2,), "float32x2")
                                b2 = T.alloc_local((1,), "float32x2")
                                x2 = T.alloc_local((1,), "float32x2")
                                s2 = T.alloc_local((width - 1,), "float32x2")
                                y2 = T.alloc_local((1,), "bfloat16x2")
                                o2 = T.alloc_local((width - 1,), "bfloat16x2")
                                for m in range(2 * width // 2):
                                    w2[m] = T.cast(
                                        T.reinterpret(
                                            w_ub[j * (2 * width // 2) + m], "bfloat16x2"
                                        ),
                                        "float32x2",
                                    )
                                    wv[2 * m] = T.extract_lane(w2[m], 0)
                                    wv[2 * m + 1] = T.extract_lane(w2[m], 1)
                                if bias:
                                    b2[0] = T.cast(
                                        T.reinterpret(b_ub[j], "bfloat16x2"), "float32x2"
                                    )
                                    bv[0] = T.extract_lane(b2[0], 0)
                                    bv[1] = T.extract_lane(b2[0], 1)
                                else:
                                    bv[0] = T.cast(0, "float32")
                                    bv[1] = T.cast(0, "float32")
                                for i in step_rows:
                                    x2[0] = T.cast(
                                        T.reinterpret(x_ub[s, i, j], "bfloat16x2"),
                                        "float32x2",
                                    )
                                    tok[0] = T.extract_lane(x2[0], 0)
                                    tok[1] = T.extract_lane(x2[0], 1)
                                    for k in T.unroll(width - 1):
                                        s2[k] = T.cast(
                                            T.reinterpret(
                                                st_ub[s, i, j * (width - 1) + k], "bfloat16x2"
                                            ),
                                            "float32x2",
                                        )
                                        tap[2 * k] = T.extract_lane(s2[k], 0)
                                        tap[2 * k + 1] = T.extract_lane(s2[k], 1)
                                    acc[0] = bv[0]
                                    acc[1] = bv[1]
                                    for k in T.unroll(width - 1):
                                        acc[0] = acc[0] + tap[k] * wv[k]
                                        acc[1] = acc[1] + tap[width - 1 + k] * wv[width + k]
                                    acc[0] = acc[0] + tok[0] * wv[width - 1]
                                    acc[1] = acc[1] + tok[1] * wv[2 * width - 1]
                                    if silu:
                                        acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                        acc[1] = acc[1] / (1 + T.exp(-acc[1]))
                                    y2[0] = T.cast(T.float32x2(acc[0], acc[1]), "bfloat16x2")
                                    y_ub[s, i, j] = T.reinterpret(y2[0], "int32")
                                    o2[0] = T.cast(T.float32x2(tap[1], tap[2]), "bfloat16x2")
                                    o2[1] = T.cast(T.float32x2(tok[0], tap[width]), "bfloat16x2")
                                    o2[2] = T.cast(
                                        T.float32x2(tap[width + 1], tok[1]), "bfloat16x2"
                                    )
                                    for k in T.unroll(width - 1):
                                        so_ub[s, i, j * (width - 1) + k] = T.reinterpret(
                                            o2[k], "int32"
                                        )
                if interleave:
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


class AscendCausalConv1dUpdateB64Opt2Kernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Two-step static b64 bf16 image; everything else delegates to the small image."""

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
        self._eligible = (
            call.width == 4
            and call.dim % _base._DMA_ELEMS_16BIT == 0
            and call.dim % 2 == 0
            and dtype == "bfloat16"
        )
        self._plain = None
        if self._eligible:
            from . import causal_conv_small as _small

            self._channels, self._groups = _small._band(call.dim)
            self._row_blocks = _base._UPDATE_BAND_ROW_BLOCKS
            self._threads = min(1024, -(-(self._channels // 2) // 32) * 32)
            self._small = _small.AscendCausalConv1dUpdateSmallKernel(call)
        self._bias_t = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias_t if bias is None else bias
        rows = conv_state.shape[0]
        if (
            not self._eligible
            or rows != 64
            or x.data_ptr() % _base._DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _base._DMA_ALIGN_BYTES
            or weight.data_ptr() % _base._DMA_ALIGN_BYTES
            or bias.data_ptr() % _base._DMA_ALIGN_BYTES
        ):
            if self._plain is None:
                self._plain = self._small
            return self._plain(x, weight, conv_state, bias)
        run = _update_banded_pair_bf16x2_2step(
            self.dim,
            4,
            self._dtype,
            self._bias,
            self._silu,
            self._channels,
            self._groups,
            self._row_blocks,
            4,
            self._threads,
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

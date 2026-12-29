"""Env-gated b64 image for ``CausalConv1dUpdateFwdOp`` (Ascend 950, dav-3510).

The bf16 pair-packed program (v13, ``causal_conv._update_banded_pair``) unpacks a
32-bit word holding two bfloat16 values with shifts and masks (``word << 16``,
``word & 0xFFFF0000``) and repacks a pair of results the same way.  That is a cheap
bit-pun, but it is several scalar ops per word, and the bf16 b64 case is instruction
issue bound: 56 blocks x one 8-row step, with a 1.3 us SimtVF pass that cannot overlap
the DMA (the VF call is opaque to AutoSchedule).

This image keeps the program shape, grid and the exact arithmetic order (bias first,
then history taps, token, SiLU, one rounding) but replaces every bit-level pack/unpack
with the hardware packed conversion:

  * widen a weight/bias/token/state word: ``T.reinterpret(word, "bfloat16x2")`` then
    ``T.cast(..., "float32x2")`` -> ``__bfloat1622float2``, one instruction for the pair;
  * narrow the result pair: ``T.cast(T.float32x2(a, b), "bfloat16x2")`` ->
    ``__float22bfloat162_rn``, the same round-to-nearest-even as the scalar cast;
  * advance the state with the same packed casts, since a bfloat16 -> float32 -> bfloat16
    round trip is exact.

The b64 call is a single 8-row step on 56 blocks (7 bands x 8 row blocks).  Its
program is therefore compiled for that fixed shape: no dynamic ``rows``, no outer step
loop, no version counter for double buffering, and no per-row ``i < count_rows``
guards.  Those were runtime work in the dynamic pair program; removing them shrinks the
SimtVF body further while the transfers and arithmetic stay the same.

Served only for aligned bf16 width-4 dim%-16 calls with batch 64 and step 8; every other
call delegates to the image selected before this one (F16H2 / small-batch / shipped),
unchanged.  Off by default in the dev tree; the submission candidate flips the default to
1 inside ``causal_conv_small.py``.  ``TILEOPS_VECA_CAUSALCONV_B64_OPT=0`` reverts.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import CausalConv1dUpdateFwdInterface

from . import causal_conv as _base


@functools.lru_cache(maxsize=64)
def _update_banded_pair_bf16x2(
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
    """Static b64 ``_update_banded_pair`` with bfloat16x2 packed unpack/repack.

    The caller only invokes this for batch 64 with ``rows_per_step == row_blocks == 8``
    (56 blocks, one 8-row step each), so the row extent is a compile-time 64 and the
    step loop plus its guards disappear.  Same transfers, grid, one buffer per operand,
    and the same per-element arithmetic order as the pair program.
    """
    rows = 64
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
                first = band * rows_per_step
                T.copy(
                    X[first : first + rows_per_step, channel // 2 : (channel + count) // 2],
                    x_ub[:rows_per_step, : count // 2],
                )
                T.copy(
                    State[
                        first : first + rows_per_step,
                        channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                    ],
                    st_ub[:rows_per_step, : count * (width - 1) // 2],
                )
                if not ablate:
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(half):
                            if j < count // 2:
                                wv = T.alloc_local((2 * width,), "float32")
                                bv = T.alloc_local((2,), "float32")
                                tok = T.alloc_local((2,), "float32")
                                tap = T.alloc_local((2 * (width - 1),), "float32")
                                acc = T.alloc_local((2,), "float32")
                                # One hardware conversion per 32-bit word instead of
                                # the two shifts/masks the pair program uses.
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
                                        T.reinterpret(x_ub[i, j], "bfloat16x2"),
                                        "float32x2",
                                    )
                                    tok[0] = T.extract_lane(x2[0], 0)
                                    tok[1] = T.extract_lane(x2[0], 1)
                                    for k in T.unroll(width - 1):
                                        s2[k] = T.cast(
                                            T.reinterpret(
                                                st_ub[i, j * (width - 1) + k], "bfloat16x2"
                                            ),
                                            "float32x2",
                                        )
                                        tap[2 * k] = T.extract_lane(s2[k], 0)
                                        tap[2 * k + 1] = T.extract_lane(s2[k], 1)
                                    # Same order as the pair program: bias, history
                                    # taps, token, SiLU, then one rounding.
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
                                    # One packed rounding to the two bfloat16 results
                                    # (same as the scalar casts, twice).
                                    y2[0] = T.cast(T.float32x2(acc[0], acc[1]), "bfloat16x2")
                                    y_ub[i, j] = T.reinterpret(y2[0], "int32")
                                    # Advance the shift register: word 0 is (even s1,
                                    # even s2), word 1 (even token, odd s0), word 2
                                    # (odd s1, odd token).
                                    o2[0] = T.cast(T.float32x2(tap[1], tap[2]), "bfloat16x2")
                                    o2[1] = T.cast(
                                        T.float32x2(tok[0], tap[width]), "bfloat16x2"
                                    )
                                    o2[2] = T.cast(
                                        T.float32x2(tap[width + 1], tok[1]), "bfloat16x2"
                                    )
                                    for k in T.unroll(width - 1):
                                        so_ub[i, j * (width - 1) + k] = T.reinterpret(
                                            o2[k], "int32"
                                        )
                T.copy(
                    y_ub[:rows_per_step, : count // 2],
                    Y[
                        first : first + rows_per_step,
                        channel // 2 : (channel + count) // 2,
                    ],
                )
                T.copy(
                    so_ub[:rows_per_step, : count * (width - 1) // 2],
                    State[
                        first : first + rows_per_step,
                        channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                    ],
                )

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendCausalConv1dUpdateB64OptKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """b64 bf16 image with bfloat16x2 packed unpack/repack; everything else delegates."""

    devices = frozenset({"npu"})

    # The kernel selected before this image (F16H2 / small / shipped); set by
    # ``kernels/ascend/__init__.py`` when the gate is on.
    fallback_type = None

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
            and dtype == "bfloat16"
        )
        self._plain = None
        self._small = None
        if self._eligible:
            from . import causal_conv_small as _small

            self._channels, self._groups = _small._band(call.dim)
            self._row_blocks = _base._UPDATE_BAND_ROW_BLOCKS
            self._threads = min(1024, -(-(self._channels // 2) // 32) * 32)
            self._cap = max(
                1,
                (_base._UPDATE_UB_BUDGET - self._channels * (4 + 1) * 2)
                // (self._channels * 2 * 4 * self._stages),
            )
            self._fixed_rows = int(os.environ.get("TILEOPS_VECA_CC_ROWS", "0") or 0)
            self._small = _small.AscendCausalConv1dUpdateSmallKernel(call)
        self._bias_t = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def _step_rows(self, rows):
        if self._fixed_rows:
            return max(1, min(self._fixed_rows, self._cap))
        return self._small._rows_per_step(rows)

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias_t if bias is None else bias
        rows = conv_state.shape[0]
        step_rows = self._step_rows(rows) if self._eligible else 0
        if (
            not self._eligible
            or rows != 64
            or step_rows != 8
            or x.data_ptr() % _base._DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _base._DMA_ALIGN_BYTES
            or weight.data_ptr() % _base._DMA_ALIGN_BYTES
            or bias.data_ptr() % _base._DMA_ALIGN_BYTES
        ):
            if self._plain is None:
                if self._small is not None:
                    self._plain = self._small
                elif self.fallback_type is not None:
                    self._plain = self.fallback_type(self._call)
                else:
                    self._plain = _base.AscendCausalConv1dUpdateKernel(self._call)
            return self._plain(x, weight, conv_state, bias)
        run = _update_banded_pair_bf16x2(
            self.dim,
            4,
            self._dtype,
            self._bias,
            self._silu,
            self._channels,
            self._groups,
            self._row_blocks,
            step_rows,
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

"""Env-gated small-batch image for ``CausalConv1dUpdateFwdOp`` (Ascend 950, dav-3510).

One routing change over the shipped kernel, with the same arithmetic and layout contract:
the pair-packed bf16 program (shipped ``v13``) takes its step height from the batch.

The shipped kernel stages 16 rows a step.  A batch of 64 then has ``ceil(64/16) = 4`` row
groups, so only 4 of the 8 row blocks per channel band do any work -- 28 of the 56 vector
cores.  Staging 8 rows makes 8 groups and fills all 56; a batch of 256 keeps 16 (16 groups,
2 steps a block).  Measured with the read-flush protocol, one window: b64 0.0088 -> 0.0055
ms (MBU 40.3 -> 63.6), b256 0.0148 -> 0.0148, b1 0.0029 -> 0.0029.  The step is chosen per
forward call because the batch is a runtime value (``rows`` is dynamic in the program).

fp16 stays on the shipped scalar banded program (v9): a pair-packed fp16 pass exists in
``causal_conv_f16pair.py`` but its fp16-to-fp32 unpack costs more than the packed loads
save (0.0136 -> 0.0263 ms on qwen3-next-decode-b64-float16), so it is not wired here.

The batch-64 bf16 call (step 8) is served by the static bfloat16x2 image in
``causal_conv_b64opt.py`` when ``TILEOPS_VECA_CAUSALCONV_B64_OPT`` is on (default 1 in this
candidate); every other bf16 call keeps the pair program above.

``TILEOPS_VECA_CAUSALCONV_SMALL=1`` selects this class through
``kernels/ascend/__init__.py`` (the shared file sets it by default).  Every call this image
does not serve (non-bf16, width != 4, ``dim % 16 != 0``, unaligned buffer) delegates to the
shipped kernel unchanged.
"""

import os

import torch

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import CausalConv1dUpdateFwdInterface

from . import causal_conv as _base


def _band(dim):
    """The channel band and group count the shipped constructor picks for *dim*."""
    channels = _base._UPDATE_BAND_CHANNELS
    needed = -(-dim // _base._UPDATE_BAND_CHANNEL_GROUPS)
    if needed > channels:
        channels = -(-needed // _base._DMA_ELEMS_16BIT) * _base._DMA_ELEMS_16BIT
    return channels, _base._UPDATE_BAND_CHANNEL_GROUPS




class AscendCausalConv1dUpdateSmallKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """The shipped bf16 pair-packed kernel with the step height fitted to the batch.

    Width 4, ``dim % 16 == 0`` and bfloat16 is served here through
    ``causal_conv._update_banded_pair`` with a batch-chosen step height.  Every other call
    -- fp16, other widths, unaligned dims, unaligned buffers -- delegates to the shipped
    kernel class, so this image cannot change a call the shipped one serves differently.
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
            and dtype == "bfloat16"
        )
        self._plain = None
        if self._eligible:
            self._channels, self._groups = _band(call.dim)
            self._row_blocks = _base._UPDATE_BAND_ROW_BLOCKS
            # A lane per channel pair; the band's taps and bias are read once a step.
            self._threads = min(1024, -(-(self._channels // 2) // 32) * 32)
            # UB cap: the pair-packed step keeps two buffers a version pair (result aliases
            # x, advanced state aliases state); the band's weights and bias are the rest of
            # the budget.  Same formula as the shipped constructor (impls v7/v8/v13).
            self._cap = max(
                1,
                (_base._UPDATE_UB_BUDGET - self._channels * (4 + 1) * 2)
                // (self._channels * 2 * 4 * self._stages),
            )
            self._fixed_rows = int(os.environ.get("TILEOPS_VECA_CC_ROWS", "0") or 0)
        # b64 bf16 image with bfloat16x2 packed conversions (separate module).  Default
        # on in this candidate (batch 64, step 8); TILEOPS_VECA_CAUSALCONV_B64_OPT=0
        # reverts to the pair program above.
        _b64raw = os.environ.get("TILEOPS_VECA_CAUSALCONV_B64_OPT", "2").strip().lower()
        self._b64_opt = _b64raw not in ("", "0")
        # 2 selects the 2-step static image (experiment); 1 the single-step image.
        self._b64_opt2 = _b64raw == "2" 
        self._b64 = None
        self._bias_t = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def _rows_per_step(self, rows):
        """Step height for a batch: minimize the worst block's staged rows.

        A step of ``r`` rows makes ``ceil(rows/r)`` row groups; each band's ``row_blocks``
        blocks walk them round-robin, so a block stages ``ceil(groups/row_blocks) * r``
        rows while ``min(row_blocks, groups)`` of them are active.  The cost is the worst
        block's rows over the active blocks; ties prefer the taller step (fewer round
        trips and VF calls).  Batch 64, 768 channels: 8 rows gives 1 against 4 for the
        shipped 16; batch 256 keeps 16.
        """
        if self._fixed_rows:
            return max(1, min(self._fixed_rows, self._cap))
        best = None
        for r in range(1, min(16, self._cap) + 1):
            groups = -(-rows // r)
            active = min(self._row_blocks, groups)
            steps = -(-groups // self._row_blocks)
            cost = steps * r / active
            key = (round(cost, 9), -r)
            if best is None or key < best[0]:
                best = (key, r)
        return best[1]

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias_t if bias is None else bias
        # Unaligned buffers keep the shipped scalar program (the banded program's
        # transfers start on a 32-byte boundary).
        if (
            not self._eligible
            or x.data_ptr() % _base._DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _base._DMA_ALIGN_BYTES
            or weight.data_ptr() % _base._DMA_ALIGN_BYTES
            or bias.data_ptr() % _base._DMA_ALIGN_BYTES
        ):
            if self._plain is None:
                self._plain = _base.AscendCausalConv1dUpdateKernel(self._call)
            return self._plain(x, weight, conv_state, bias)
        rows = conv_state.shape[0]
        if self._b64_opt and rows == 64 and self._rows_per_step(rows) == 8:
            if self._b64 is None:
                if getattr(self, "_b64_opt2", False):
                    from . import causal_conv_b64opt2 as _b64opt

                    self._b64 = _b64opt.AscendCausalConv1dUpdateB64Opt2Kernel(self._call)
                else:
                    from . import causal_conv_b64opt as _b64opt

                    self._b64 = _b64opt.AscendCausalConv1dUpdateB64OptKernel(self._call)
            return self._b64(x, weight, conv_state, bias)
        run = _base._update_banded_pair(
            self.dim,
            4,
            self._dtype,
            self._bias,
            self._silu,
            self._channels,
            self._groups,
            self._row_blocks,
            self._rows_per_step(rows),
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

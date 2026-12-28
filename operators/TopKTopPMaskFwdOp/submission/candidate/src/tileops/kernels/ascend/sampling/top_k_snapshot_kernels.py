"""Wrappers binding the Stage-4 TopKMask/TopKTopPMask delivery snapshots (Ascend 950)."""

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling.call_spec import (
    TopKMaskFwdInterface,
    TopKTopPMaskFwdInterface,
)
from tileops.kernels.ascend.sampling.top_k_mask_snapshot import (
    _top_k_mask_kernel,
    top_k_mask_plan,
)
from tileops.kernels.ascend.sampling.top_k_top_p_mask_snapshot import (
    _top_k_top_p_mask_kernel,
    _top_k_top_p_mask_kernel_split,
    top_k_top_p_mask_plan,
    top_k_top_p_mask_split_spec,
)


class _SnapshotMaskKernel(Kernel):
    devices = frozenset({"npu"})
    plan_fn = None
    build_fn = None

    @classmethod
    def refusal(cls, call):
        try:
            cls.plan_fn(call.batch, call.vocab, call.dtype)
        except Exception as exc:  # noqa: BLE001 - the interface reports refusals as text
            return str(exc)
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        plan = self.plan_fn(call.batch, call.vocab, call.dtype)
        self.kernel = self.build_fn(call.batch, call.vocab, call.dtype)(
            block_size=plan["block_size"], slots=plan["slots"]
        )


class AscendTopKMaskSnapshotKernel(_SnapshotMaskKernel, TopKMaskFwdInterface):
    plan_fn = staticmethod(top_k_mask_plan)
    build_fn = staticmethod(_top_k_mask_kernel)

    def forward(self, logits, k):
        out = torch.empty_like(logits)
        self.kernel(logits.view(-1), k, out.view(-1))
        return out


class AscendTopKTopPMaskSnapshotKernel(_SnapshotMaskKernel, TopKTopPMaskFwdInterface):
    plan_fn = staticmethod(top_k_top_p_mask_plan)
    build_fn = staticmethod(_top_k_top_p_mask_kernel)

    def __init__(self, call):
        Kernel.__init__(self, device_index=call.device.index)
        self.call = call
        plan = self.plan_fn(call.batch, call.vocab, call.dtype)
        self._split = top_k_top_p_mask_split_spec(call.batch, call.vocab, call.dtype)
        if self._split is None:
            self.kernel = self.build_fn(call.batch, call.vocab, call.dtype)(
                block_size=plan["block_size"], slots=plan["slots"]
            )
        else:
            self.kernel = _top_k_top_p_mask_kernel_split(
                call.batch, call.vocab, call.dtype, self._split["K"]
            )(block_size=self._split["block_size"], slots=self._split["slots"])
        self._ws = None

    def forward(self, logits, k, p):
        out = torch.empty_like(logits)
        if self._split is None:
            self.kernel(logits.view(-1), k, p, out.view(-1))
            return out
        if self._ws is None:
            spec = self._split
            pos_t = torch.int16 if spec["ws_pos_dtype"] == "int16" else torch.int32
            device = logits.device
            self._ws = (
                torch.empty(spec["ws_vals_shape"], dtype=logits.dtype, device=device),
                torch.empty(spec["ws_pos_shape"], dtype=pos_t, device=device),
                torch.empty(spec["ws_cnt_shape"], dtype=torch.int16, device=device),
            )
        self.kernel(logits.view(-1), k, p, out.view(-1), *self._ws)
        return out


register_kernel_type("TopKMaskFwdOp", "ascend", AscendTopKMaskSnapshotKernel)
register_kernel_type("TopKTopPMaskFwdOp", "ascend", AscendTopKTopPMaskSnapshotKernel)

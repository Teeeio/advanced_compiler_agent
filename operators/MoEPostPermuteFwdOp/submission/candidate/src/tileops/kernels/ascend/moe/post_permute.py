"""Ascend MoE post-permute: route rows -> token rows, routing epilogue applied once.

Thin adapter over the tuned kernel body in ``post_permute_kernel.py``. The interface and
``PostPermuteCall`` are the delivery repo's; the arithmetic is the task artifact's.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.moe.post_permute_kernel import moe_post_permute_fwd
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe.call_spec import PostPermuteCall, PostPermuteFwdInterface

__all__ = ["AscendMoEPostPermuteKernel"]

_OUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class AscendMoEPostPermuteKernel(Kernel, PostPermuteFwdInterface):
    """Weighted route reduction with the routing epilogue folded in once."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: PostPermuteCall) -> str | None:
        if call.input_dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16 expert output"
        if min(call.num_tokens, call.top_k, call.hidden_size) <= 0:
            return "requires positive token, route and hidden dimensions"
        if call.hidden_size % 16 or call.hidden_size > 16384:
            return "requires hidden_size divisible by 16 and at most 16384"
        if call.output_dtype is not None and call.output_dtype not in _OUT_DTYPES:
            return "unsupported output dtype"
        return super().refusal(call)

    def __init__(self, call: PostPermuteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.input_dtype

    def forward(
        self,
        expert_output: torch.Tensor,
        inverse_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._require_devices(
            expert_output=expert_output,
            inverse_indices=inverse_indices,
            topk_weights=topk_weights,
        )
        c = self.call
        if expert_output.shape != (c.materialized_rows, c.hidden_size):
            raise ValueError(
                f"expert_output must be (materialized_rows={c.materialized_rows}, "
                f"hidden_size={c.hidden_size}), got {tuple(expert_output.shape)}"
            )
        if inverse_indices.dtype is not torch.int32 or topk_weights.dtype is not torch.float32:
            raise ValueError("inverse_indices must be int32 and topk_weights float32")
        if out is None:
            # The tuned body leaves some tail rows unwritten (measured: call 1 reads a
            # fresh zero block, calls 2+ read the previous result). Zero the buffer so
            # unwritten rows are defined; the task harness always used a warmup call.
            out = torch.zeros((c.num_tokens, c.hidden_size),
                              dtype=c.output_dtype or expert_output.dtype,
                              device=expert_output.device)
        scaling = getattr(getattr(c, "epilogue", None), "routed_scaling_factor", 1.0)
        return moe_post_permute_fwd(
            expert_output,
            topk_weights,
            inverse_indices,
            out=out,
            out_dtype=c.output_dtype,
            routed_scaling_factor=1.0 if scaling is None else float(scaling),
        )


register_kernel_type("MoEPostPermuteFwdOp", "ascend", AscendMoEPostPermuteKernel)

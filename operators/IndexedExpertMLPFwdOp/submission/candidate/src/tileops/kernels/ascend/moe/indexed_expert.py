"""Ascend route-indexed small-M expert MLP: route statistics, gate/up and down projections.

Thin adapters over the tuned Stage-4 kernel bodies in ``indexed_expert_kernel.py``.  The
interfaces and ``IndexedExpertCall`` are the delivery repo's; the arithmetic, the grouped
dispatch and the fused SiLU are the task artifact's.  The tuned body already exports the
three entry points wrapped here (``route_stats_forward`` / ``gate_up_forward`` /
``down_forward``), so each adapter only maps the interface's call onto them -- it adds no
tiling, no dispatch branch and no fixed shape.

Three wrappers share the one ``IndexedExpertMLPFwdOp`` manifest key, so their
``register_kernel_type`` keys are the per-interface dispatch keys the repo already uses for
multi-kernel ops (``InstanceNormFwdOp`` / ``BatchNormFwdOp`` / ``TopKTopPMaskFwdOp``): a
single literal ``"ascend"`` for all three would be one dict slot and raise ``BackendError``
on the second registration.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.moe.indexed_expert_kernel import (
    down_forward,
    gate_up_forward,
    route_stats_forward,
    wr_forward,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe.call_spec import (
    IndexedExpertCall,
    IndexedExpertDownFwdInterface,
    IndexedExpertGateUpFwdInterface,
    IndexedRouteStatsFwdInterface,
    IndexedWeightedReduceFwdInterface,
)

__all__ = [
    "AscendIndexedExpertDownKernel",
    "AscendIndexedExpertGateUpKernel",
    "AscendIndexedRouteStatsKernel",
    "AscendIndexedWeightedReduceKernel",
]

_INPUT_DTYPES = (torch.float16, torch.bfloat16)


def _dispatch_mode(call: IndexedExpertCall) -> str:
    """The dispatch branch the tuned body selects: grouped for >1 token, else direct.

    ``IndexedExpertCall.grouped_dispatch`` is the same rule the op and the reference
    ``build_pipeline`` use, so the wrapper never disagrees with the metadata it is handed.
    """
    return "grouped" if call.grouped_dispatch else "direct"


class AscendIndexedRouteStatsKernel(Kernel, IndexedRouteStatsFwdInterface):
    """Per-expert route counts, per-route ranks, then each expert's route list, on device."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: IndexedExpertCall) -> str | None:
        if min(call.num_tokens, call.top_k, call.num_experts) <= 0:
            return "requires positive token, route and expert extents"
        return super().refusal(call)

    def __init__(self, call: IndexedExpertCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype

    def forward(self, expert_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self._require_devices(expert_ids=expert_ids, out=out)
        c = self.call
        if (
            tuple(expert_ids.shape) != (c.num_tokens, c.top_k)
            or expert_ids.dtype is not torch.int32
        ):
            raise ValueError(
                f"expert_ids must be ({c.num_tokens}, {c.top_k}) int32, got "
                f"{tuple(expert_ids.shape)} {expert_ids.dtype}"
            )
        size = IndexedRouteStatsFwdInterface.output_size(c)
        if tuple(out.shape) != (size,) or out.dtype is not torch.int32:
            raise ValueError(f"out must be ({size},) int32")
        return route_stats_forward(expert_ids, out)


class AscendIndexedExpertGateUpKernel(Kernel, IndexedExpertGateUpFwdInterface):
    """Each token's routed gate/up projection with ``silu(gate) * up`` fused into the epilogue."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: IndexedExpertCall) -> str | None:
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16 activations and weights"
        if min(
            call.num_tokens, call.top_k, call.num_experts, call.hidden_size, call.ffn_size
        ) <= 0:
            return "requires positive token, route, expert, hidden and ffn extents"
        return super().refusal(call)

    def __init__(self, call: IndexedExpertCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype

    def forward(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._require_devices(
            a=a,
            weights=weights,
            expert_ids=expert_ids,
            route_metadata=route_metadata,
            out=out,
        )
        c = self.call
        if tuple(a.shape) != (c.num_tokens, c.hidden_size):
            raise ValueError(
                f"a must be ({c.num_tokens}, {c.hidden_size}), got {tuple(a.shape)}"
            )
        if tuple(weights.shape) != (c.num_experts, 2 * c.ffn_size, c.hidden_size):
            raise ValueError(
                f"weights must be ({c.num_experts}, {2 * c.ffn_size}, {c.hidden_size}), "
                f"got {tuple(weights.shape)}"
            )
        if (
            tuple(expert_ids.shape) != (c.num_tokens, c.top_k)
            or expert_ids.dtype is not torch.int32
        ):
            raise ValueError(f"expert_ids must be ({c.num_tokens}, {c.top_k}) int32")
        return gate_up_forward(
            a,
            weights,
            expert_ids,
            route_metadata,
            out,
            dispatch_mode=_dispatch_mode(c),
        )


class AscendIndexedExpertDownKernel(Kernel, IndexedExpertDownFwdInterface):
    """Each route's activated hidden row contracted with its expert's down projection."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: IndexedExpertCall) -> str | None:
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16 activations and weights"
        if min(
            call.num_tokens, call.top_k, call.num_experts, call.hidden_size, call.ffn_size
        ) <= 0:
            return "requires positive token, route, expert, hidden and ffn extents"
        return super().refusal(call)

    def __init__(self, call: IndexedExpertCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype

    def forward(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._require_devices(
            a=a,
            weights=weights,
            expert_ids=expert_ids,
            route_metadata=route_metadata,
            out=out,
        )
        c = self.call
        if tuple(a.shape) != (c.num_tokens, c.top_k, c.ffn_size):
            raise ValueError(
                f"a must be ({c.num_tokens}, {c.top_k}, {c.ffn_size}), got {tuple(a.shape)}"
            )
        if tuple(weights.shape) != (c.num_experts, c.hidden_size, c.ffn_size):
            raise ValueError(
                f"weights must be ({c.num_experts}, {c.hidden_size}, {c.ffn_size}), "
                f"got {tuple(weights.shape)}"
            )
        if (
            tuple(expert_ids.shape) != (c.num_tokens, c.top_k)
            or expert_ids.dtype is not torch.int32
        ):
            raise ValueError(f"expert_ids must be ({c.num_tokens}, {c.top_k}) int32")
        return down_forward(
            a,
            weights,
            expert_ids,
            route_metadata,
            out,
            dispatch_mode=_dispatch_mode(c),
        )


register_kernel_type("IndexedExpertMLPFwdOp", "ascend_route_stats", AscendIndexedRouteStatsKernel)
register_kernel_type("IndexedExpertMLPFwdOp", "ascend_expert_gate_up", AscendIndexedExpertGateUpKernel)
class AscendIndexedWeightedReduceKernel(Kernel, IndexedWeightedReduceFwdInterface):
    """Each token's routes weighted by the router and summed into one row, in place."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: IndexedExpertCall) -> str | None:
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16 route outputs"
        if min(call.num_tokens, call.top_k, call.hidden_size) <= 0:
            return "requires positive token, route and hidden extents"
        if call.routed_scaling_factor <= 0:
            return "requires a positive routed_scaling_factor"
        return super().refusal(call)

    def __init__(self, call: IndexedExpertCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self.scaling = float(call.routed_scaling_factor)

    def forward(
        self,
        expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        self._require_devices(expert_output=expert_output, topk_weights=topk_weights, output=output)
        c = self.call
        if tuple(expert_output.shape) != (c.num_tokens, c.top_k, c.hidden_size):
            raise ValueError(
                f"expert_output must be ({c.num_tokens}, {c.top_k}, {c.hidden_size}), "
                f"got {tuple(expert_output.shape)}"
            )
        if tuple(topk_weights.shape) != (c.num_tokens, c.top_k):
            raise ValueError(
                f"topk_weights must be ({c.num_tokens}, {c.top_k}), got {tuple(topk_weights.shape)}"
            )
        if topk_weights.dtype is not torch.float32:
            raise ValueError(f"topk_weights must be float32, got {topk_weights.dtype}")
        if tuple(output.shape) != (c.num_tokens, c.hidden_size):
            raise ValueError(
                f"output must be ({c.num_tokens}, {c.hidden_size}), got {tuple(output.shape)}"
            )
        return wr_forward(expert_output, topk_weights, output, scaling=self.scaling)


register_kernel_type("IndexedExpertMLPFwdOp", "ascend_expert_down", AscendIndexedExpertDownKernel)
register_kernel_type(
    "IndexedExpertMLPFwdOp", "ascend_weighted_reduce", AscendIndexedWeightedReduceKernel
)

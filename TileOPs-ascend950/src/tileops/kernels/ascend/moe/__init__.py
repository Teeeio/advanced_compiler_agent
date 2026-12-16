"""Ascend implementations of the MoE routing boundaries and experts."""

import importlib

from tileops.kernels.ascend.moe.fused_topk import AscendFusedTopKKernel
from tileops.kernels.ascend.moe.fused_topk_tuned import AscendFusedTopKTunedKernel
from tileops.kernels.ascend.moe.indexed_expert import (
    AscendIndexedExpertDownKernel,
    AscendIndexedExpertGateUpKernel,
    AscendIndexedRouteStatsKernel,
    AscendIndexedWeightedReduceKernel,
)
from tileops.kernels.ascend.moe.permute_align import AscendMoEPermuteAlignKernel
from tileops.kernels.ascend.moe.pre_permute import AscendMoEPrePermuteKernel
from tileops.kernels.ascend.moe.shared_expert import AscendSharedExpertMLPKernel

# Why each optional module below could not be imported, by module name. A module's
# import is what registers its kernels, so a module that does not import leaves its ops
# to another implementation (the in-tree one, or a refusal at the call).
IMPORT_FAILURES: dict[str, str] = {}


def _optional(module: str, name: str) -> object:
    """The class *name* of *module*, or ``None`` when the module cannot be imported.

    Each module here needs a tilelang build with the ascend API it uses. Guarding them
    one by one keeps an unavailable API to its own kernel: guarded as one statement, a
    single ``ImportError`` (a tilelang without ``ascend.language.simd``, say) also left
    the kernels whose modules imported fine unregistered, and their ops reported
    ``OpNotAvailableError`` naming no ascend target. The reason is kept in
    :data:`IMPORT_FAILURES` so a missing registration names itself.
    """
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as exc:  # tilelang is unavailable, or lacks the API this module uses
        IMPORT_FAILURES[module] = f"{type(exc).__name__}: {exc}"
        return None


AscendMoEGroupedGemmKernel = _optional(
    "tileops.kernels.ascend.moe.grouped_gemm", "AscendMoEGroupedGemmKernel"
)
AscendMoEGroupedGemmFP8Kernel = _optional(
    "tileops.kernels.ascend.moe.grouped_gemm_fp8", "AscendMoEGroupedGemmFP8Kernel"
)
AscendMoEPostPermuteKernel = _optional(
    "tileops.kernels.ascend.moe.post_permute", "AscendMoEPostPermuteKernel"
)

__all__ = [
    "AscendFusedTopKKernel",
    "AscendFusedTopKTunedKernel",
    "AscendIndexedExpertDownKernel",
    "AscendIndexedExpertGateUpKernel",
    "AscendIndexedRouteStatsKernel",
    "AscendIndexedWeightedReduceKernel",
    "AscendMoEGroupedGemmFP8Kernel",
    "AscendMoEGroupedGemmKernel",
    "AscendMoEPermuteAlignKernel",
    "AscendMoEPostPermuteKernel",
    "AscendMoEPrePermuteKernel",
    "AscendSharedExpertMLPKernel",
]

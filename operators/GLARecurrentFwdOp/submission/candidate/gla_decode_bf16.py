"""bf16-row variant wrapper for GLARecurrentFwdOp (new gate ``TILEOPS_GLA_BF16``).

Copy-on-write wrapper around the delivered ``AscendGLADecodeKernel``: it serves the
batch=1 128x128 bfloat16 single-step shapes, but swaps the compiled body for
``gla_decode_simd_bf16.build`` (11 vector instructions per state row instead of 16;
see that module for the instruction accounting and the numerical trade).

The NewState store policy follows the current default route per shape so an A/B is
apples-to-apples: b1-h8/h16 use the delivered UB->GM default 4 (``store_l2=None``),
b1-h32/h48/h64 use the L2 write-allocate 0 the default ``ascend-glal2`` uses.

Nothing here runs unless ``TILEOPS_GLA_BF16=1`` (see the end of
``tileops/kernels/ascend/__init__.py``); the delivered files and the existing
L2/SPLIT/ASYNC variants are not modified.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention import gla_decode  # noqa: F401
from tileops.kernels.ascend.linear_attention.gla_decode import (
    AscendGLADecodeKernel,
    _IMPL,
)
from tileops.kernels.ascend.linear_attention.gla_decode_simd_bf16 import (
    build as build_simd_bf16,
)
from tileops.kernels.linear_attention.call_spec import GLADecodeCall

__all__ = ["AscendGLADecodeBf16Kernel"]


class AscendGLADecodeBf16Kernel(AscendGLADecodeKernel):
    """Delivered GLA decode kernel with the bf16-row (11 instr/row) SIMD body."""

    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend-glal2", "ascend"})

    @classmethod
    def refusal(cls, call: GLADecodeCall) -> Optional[str]:
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if _IMPL != "simd":
            return "gla bf16-row variant wraps the native-SIMD body only"
        if int(getattr(call, "seq_len", 0) or 0) > 1:
            return "gla bf16-row variant covers the single-step (T=1) body only"
        if (
            call.dim_k != 128
            or call.dim_v != 128
            or call.dtype != torch.bfloat16
        ):
            return "gla bf16-row variant is the 128x128 bfloat16 SIMD body"
        # Only the launch-bound batch=1 shapes are VF-bound (b8 is DMA-bound at the
        # 2.36 TB/s AIV ceiling); b8 keeps the delivered fp32 row body.
        if int(getattr(call, "batch", 0) or 0) != 1:
            return "gla bf16-row variant covers the batch=1 shapes only"
        return None

    def __init__(self, call):
        super().__init__(call)
        dtype = self.dtype_to_str(call.dtype)
        scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        store_l2 = None if call.heads <= 16 else 0
        self._run = build_simd_bf16(
            call.batch,
            call.heads,
            call.dim_k,
            call.dim_v,
            scale,
            dtype,
            store_l2=store_l2,
        )


register_kernel_type("GLARecurrentFwdOp", "ascend-glabf16", AscendGLADecodeBf16Kernel)

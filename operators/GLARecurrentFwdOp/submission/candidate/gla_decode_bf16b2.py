"""Full-bf16-row (B2) wrapper for GLARecurrentFwdOp (new gate ``TILEOPS_GLA_BF16B2``).

Copy-on-write wrapper around the delivered ``AscendGLADecodeKernel``: it swaps the
compiled body for ``gla_decode_simd_bf16b2.build`` (8 vector instructions per state
row: bf16 state update + bf16 readout accumulate; see that module for the
instruction accounting and the numerical trade).  Covers every 128x128 bfloat16
single-step shape (batch=1 and batch>1) so the same body can be probed on the
batch=8 manifest cases as well.

The NewState store policy follows the current default route per shape so an A/B is
apples-to-apples: b1-h8/h16 use the delivered UB->GM default 4 (``store_l2=None``),
everything else uses the L2 write-allocate 0 of ``ascend-glal2``.

Nothing here runs unless ``TILEOPS_GLA_BF16B2=1`` (see the end of
``tileops/kernels/ascend/__init__.py``); the delivered files and the existing
bf16 / L2 / SPLIT / ASYNC / ACC2 variants are not modified.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention import gla_decode  # noqa: F401
from tileops.kernels.ascend.linear_attention.gla_decode import (
    AscendGLADecodeKernel,
    _IMPL,
)
from tileops.kernels.ascend.linear_attention.gla_decode_simd_bf16b2 import (
    build as build_simd_bf16b,
)
from tileops.kernels.linear_attention.call_spec import GLADecodeCall

__all__ = ["AscendGLADecodeBf16b2Kernel"]


class AscendGLADecodeBf16b2Kernel(AscendGLADecodeKernel):
    """Delivered GLA decode kernel with the full-bf16-row (8 instr/row) two-chain SIMD body."""

    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend-glabf16", "ascend-glal2", "ascend"}
    )

    @classmethod
    def refusal(cls, call: GLADecodeCall) -> Optional[str]:
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if _IMPL != "simd":
            return "gla bf16b variant wraps the native-SIMD body only"
        if int(getattr(call, "seq_len", 0) or 0) > 1:
            return "gla bf16b variant covers the single-step (T=1) body only"
        if (
            call.dim_k != 128
            or call.dim_v != 128
            or call.dtype != torch.bfloat16
        ):
            return "gla bf16b variant is the 128x128 bfloat16 SIMD body"
        return None

    def __init__(self, call):
        super().__init__(call)
        dtype = self.dtype_to_str(call.dtype)
        scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        store_l2 = None if (call.batch == 1 and call.heads <= 16) else 0
        self._run = build_simd_bf16b(
            call.batch,
            call.heads,
            call.dim_k,
            call.dim_v,
            scale,
            dtype,
            store_l2=store_l2,
        )


register_kernel_type("GLARecurrentFwdOp", "ascend-glabf16b2", AscendGLADecodeBf16b2Kernel)

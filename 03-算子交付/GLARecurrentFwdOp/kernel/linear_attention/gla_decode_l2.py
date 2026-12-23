"""Copy-on-write L2-store variant for GLARecurrentFwdOp (new gate ``TILEOPS_GLA_L2``).

The delivered ``gla_decode`` kernel routes the manifest shapes (DK = DV = 128, 16-bit)
to the native-SIMD body in ``gla_decode_simd``.  Its ``NewState`` UB->GM store has no
``l2_cache_ctrl``, i.e. TileLang's default 4 (NOTALLOC_CLEAN: bypass L2, write to HBM).
The state write is exactly half of the op's required bytes for every case (read state +
write new state, nothing else is large): b8-h64 writes 16.8 MiB, b1-h64 2.1 MiB.

This module registers a thin wrapper key ``ascend-glal2`` that inherits the delivered
kernel unchanged and only swaps the compiled body for ``gla_decode_simd_l2.build`` with
``store_l2=0`` (NORMAL_FIRST_VICTIM: write-back + allocate in L2).  Everything else
(grid, SIMD body, arithmetic, state load policy) is identical, so the output is
bit-identical to the delivered kernel.

``preferred_over={"ascend"}`` puts it above the delivered key; it refuses every call the
delivered SIMD body would not serve (non-128 / non-16-bit / float32 / multi-step), so
those keep using ``ascend``.

Nothing here runs unless ``TILEOPS_GLA_L2=1`` (see the end of
``tileops/kernels/ascend/__init__.py``); ``gla_decode_simd.py`` / ``gla_decode.py`` are
not modified.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention import gla_decode  # noqa: F401
from tileops.kernels.ascend.linear_attention.gla_decode import (
    AscendGLADecodeKernel,
    _IMPL,
)
from tileops.kernels.ascend.linear_attention.gla_decode_simd_l2 import (
    build as build_simd_l2,
)
from tileops.kernels.linear_attention.call_spec import GLADecodeCall

__all__ = ["AscendGLADecodeL2Kernel"]


class AscendGLADecodeL2Kernel(AscendGLADecodeKernel):
    """Delivered GLA decode kernel with the NewState store set to L2 write-allocate."""

    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call: GLADecodeCall) -> Optional[str]:
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if _IMPL != "simd":
            return "gla L2-store variant wraps the default native-SIMD body only"
        if int(getattr(call, "seq_len", 0) or 0) > 1:
            return "gla L2-store variant covers the single-step (T=1) body only"
        if (
            call.dim_k != 128
            or call.dim_v != 128
            or call.dtype not in (torch.float16, torch.bfloat16)
        ):
            return "gla L2-store variant is the 128x128 16-bit SIMD body"
        # 2026-12-22 lead: the launch-bound b1-h8/h16 shapes are 1.4-3.2pp slower with
        # store_l2=0 (same-window A/B/A); keep those on the delivered kernel.
        if int(getattr(call, "batch", 0) or 0) == 1 and int(getattr(call, "heads", 0) or 0) <= 16:
            return "gla L2-store variant gives way on the launch-bound batch=1, heads<=16 shapes"
        return None

    def __init__(self, call):
        super().__init__(call)
        # Route the exact same shape through the copy-on-write builder: store_l2=0
        # (NORMAL_FIRST_VICTIM) instead of the UB->GM default 4 (NOTALLOC_CLEAN).
        dtype = self.dtype_to_str(call.dtype)
        scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        self._run = build_simd_l2(
            call.batch,
            call.heads,
            call.dim_k,
            call.dim_v,
            scale,
            dtype,
            store_l2=0,
        )


register_kernel_type("GLARecurrentFwdOp", "ascend-glal2", AscendGLADecodeL2Kernel)

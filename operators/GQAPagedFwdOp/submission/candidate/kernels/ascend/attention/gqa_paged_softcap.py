"""Paged GQA with a positive score softcap, through the de-page path.

Every shipped packed image (v15/v19/v37 and the paged-direct mirrors) refuses
softcap, so the de-page base class cannot build an attention kernel for a call
with ``softcap > 0``.  This image keeps the base class's de-page prologue and
loads the packed v15 body built from ``gqa_varlen_softcap``, whose SIMD score
path applies ``softcap * tanh(score / softcap)`` before the online softmax.  It
is registered under a new packed-image key (``v15softcap``) so the shipped
``v15``/``v19`` targets, and the GQAVarlenFwdOp op, keep their implementations.

Only GQAPagedFwdOp's single softcap case uses it, through ``gqa_paged_rope``'s
``TILEOPS_GQAPAGED_SOFTCAP`` gate (default 0 until verified).
"""

from __future__ import annotations

from typing import ClassVar

from tileops.kernels.ascend.attention import gqa_paged as _base
from tileops.kernels.ascend.attention.gqa_varlen_softcap import (
    AscendGQAVarlenSoftcapKernel,
)
from tileops.kernels.attention.call_spec import ATTENTION_DTYPES, AttentionCall

__all__ = ["AscendGQAPagedSoftcapKernel"]

# New packed-image key: the shipped "v15"/"v19" entries and GQAVarlenFwdOp stay as-is.
_base._VARLEN_IMPLS["v15softcap"] = AscendGQAVarlenSoftcapKernel


class AscendGQAPagedSoftcapKernel(_base.AscendGQAPagedFwdKernel):
    """Read-only paged GQA with a positive softcap, served by the v15 softcap image."""

    impl_tag: ClassVar[str] = "depage-softcap"

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.page_size <= 0:
            return "requires a positive page size"
        if call.softcap <= 0.0:
            return "serves softcap calls only"
        if call.dtype not in ATTENTION_DTYPES:
            return f"requires a float16 or bfloat16 output, got {call.dtype}"
        return None

    def __init__(self, call: AttentionCall) -> None:
        _base.AscendGQAPagedFwdKernel.__init__(self, call, "v15softcap")

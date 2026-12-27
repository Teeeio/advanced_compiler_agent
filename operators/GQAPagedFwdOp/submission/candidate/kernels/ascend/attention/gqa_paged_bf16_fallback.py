"""GQAPaged de-page fallback served by the varlen op's bf16-tuned v37_kt64 image.

The paged-direct image (``gqa_paged_depage``) serves every page_size-divides-64,
non-RoPE 16-bit call.  What falls back to the shipped de-page path keeps the old
``gqa_varlen_v16_overlap`` image (v35 for prefill, v15 for decode).  That image was
tuned on the float16 paged cases and is ~3.4x slower than float16 on the bf16
prefill fallback shapes (``llama-8b-rope-prefill-bfloat16``: v35 kernel 2.21 ms vs
0.64 ms float16).  The varlen op's own bf16 image, v37_kt64 (KT=64 + ones-column +
v_l0 double buffer), is already the fast path for the 33-case varlen op.

This module selects v37_kt64 only where the de-page fallback actually runs and the
shape is what v37_kt64 wins on: bfloat16, prefill (``max_seqlen_q > batch``), and
not FP8.  Decode and every float16 call keep the shipped image.  The paged-direct
path (its own v15paged/v35paged classes) is untouched.

Gate: ``TILEOPS_GQAPAGED_BF16_FALLBACK=1`` (default 0); imported only when set, so
the default dispatch is unchanged.  Numerics use the op's own tolerance contract
(16-bit default for the non-RoPE row, 2x for RoPE); the exact A/B numbers and diffs
are in ``work/perf/note`` / the 2026-12-21 old-path audit note.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import torch

from tileops.kernels.ascend.attention import gqa_paged as _base
from tileops.kernels.ascend.attention import gqa_paged_depage as _depage
from tileops.kernels.ascend.attention.gqa_varlen_v37_kt64 import (
    AscendGQAVarlenFwdKernel as _V37,
)

__all__ = ["AscendGQAPagedBf16FallbackKernel"]

# The base class validates a requested image name against this mapping.  Registering
# the varlen image under a new key leaves the shipped "v15"/"v19" entries untouched,
# so the paged-direct path and every non-selected fallback call keep their images.
_base._VARLEN_IMPLS["v37"] = _V37


class AscendGQAPagedBf16FallbackKernel(_depage.AscendGQAPagedDepageKernel):
    """De-page fallback with the bf16/prefill image swapped to v37_kt64."""

    impl_tag: ClassVar[str] = "depage-bf16v37"

    def __init__(self, call) -> None:
        shipped = _base._varlen_impl_name(call, None)
        image = {
            "v15": _depage._DepageV15,
            "v19": _depage._DepageV35,
        }.get(shipped)
        direct = (
            image is not None
            and not call.fuse_rope
            and image.refusal(call) is None
        )
        varlen_call = dataclasses.replace(
            call,
            page_size=0,
            max_pages_per_req=0,
            seqlen_kv=0,
            empty_kv=False,
        )
        if (
            not direct
            and call.dtype == torch.bfloat16
            and shipped == "v19"
            and not call.is_fp8
            and _V37.refusal(varlen_call) is None
        ):
            # Same base construction the shipped fallback uses, but with "v37" as the
            # image name; the base forward de-pages and rotates exactly as before.
            _base.AscendGQAPagedFwdKernel.__init__(self, call, "v37")
            self._depage = None
            return
        super().__init__(call)


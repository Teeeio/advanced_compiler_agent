"""Paged-direct GQA (no eager de-page): the varlen image reads ``page_table`` itself.

The shipped ``gqa_paged`` image gathers the live K/V rows into packed tensors with
two ``index_select`` calls (plus ~15 small index kernels and a host sync over
``cu_kv[-1]``), then hands the packed tensors to the varlen kernel. This image
drops that whole prologue: the varlen image takes the pool, ``page_table`` and
``cache_seqlens`` and gathers each key tile page by page inside the kernel (the
same pattern ``mla_paged_v8.gather_page`` ships).

Two paged-direct images exist, mirroring the shipped split:
  * decode  (``max_seqlen_q <= batch``) -> ``gqa_varlen_paged``   (v15, key tile 64);
  * prefill                            -> ``gqa_varlen_v35_paged`` (v35p, key tile 128).

Calls the paged-direct images cannot serve fall back to the shipped de-page path
in this same class: a fused-RoPE call (K rotation would need the pool rows), an
FP8 call, or a page size that does not divide the key tile (e.g. 48).

Gate: the experiment image is only constructed with ``GQAPAGED_DEPAGE=1`` and is
selected by a bench/check wrapper that re-points the ``GQAPagedFwdOp`` registry
entry in-process, so no default file moves.
"""

from __future__ import annotations

import os
from typing import ClassVar

import torch

from tileops.kernels.ascend.attention import gqa_paged as _base
from tileops.kernels.ascend.attention.gqa_varlen_paged import (
    AscendGQAVarlenPagedV15Kernel as _DepageV15,
)
from tileops.kernels.ascend.attention.gqa_varlen_v35_paged import (
    AscendGQAVarlenPagedV35Kernel as _DepageV35,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQAPagedDepageKernel"]

_IMPL_ENV = "GQAPAGED_DEPAGE"


class AscendGQAPagedDepageKernel(_base.AscendGQAPagedFwdKernel):
    """Paged GQA served by a varlen image that gathers KV pages in-kernel."""

    impl_tag: ClassVar[str] = "depage"

    def __init__(self, call, varlen_impl: str | None = None) -> None:
        if os.environ.get(_IMPL_ENV, "0") in ("", "0"):
            raise RuntimeError(
                f"{type(self).__name__} is an experiment image: set {_IMPL_ENV}=1"
            )
        shipped = _base._varlen_impl_name(call, varlen_impl)
        image = {"v15": _DepageV15, "v19": _DepageV35}.get(shipped)
        if image is not None and not call.fuse_rope and image.refusal(call) is None:
            Kernel.__init__(
                self, device_index=call.device.index if call.device is not None else None
            )
            self.call = call
            self.varlen_impl = shipped
            self._head_major = False
            window = call.window_size_left
            self._window = (
                window if window >= 0 and (call.is_causal or call.window_size_right < 0) else -1
            )
            self._depage = image(call)
            self._varlen = None
            self.varlen_call = call
        else:
            # Unsupported here (fused RoPE, FP8, page size not dividing the key tile):
            # fall back to the shipped de-page path for this call.
            self._depage = None
            _base.AscendGQAPagedFwdKernel.__init__(self, call, varlen_impl)

    def forward(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        cache_seqlens: torch.Tensor,
        page_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._depage is not None:
            if cu_seqlens_q is None:
                raise ValueError(f"{type(self).__name__}: cu_seqlens_q is required")
            return self._depage(
                q, k_pool, v_pool, cu_seqlens_q, cache_seqlens, page_table, sinks
            )
        return _base.AscendGQAPagedFwdKernel.forward(
            self,
            q,
            k_pool,
            v_pool,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            q_scale,
            k_scale,
            v_scale,
            rope_cos,
            rope_sin,
            sinks,
        )

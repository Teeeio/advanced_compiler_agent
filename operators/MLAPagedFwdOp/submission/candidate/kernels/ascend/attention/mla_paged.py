"""Ascend 950 paged MLA (absorbed form).

v1 keeps the reference's math on device: gather each request's pages, score with the
device's matmul, mask causally, then ``softmax`` / ``logsumexp`` and the value product.

``mla_paged_fused`` replaces that loop for every call it serves (one query token x
64 heads per task, Cube QK with an fp32 L0C score, SIMD fp32 softmax, Cube PV
accumulated in L0C). It serves both prefill (``s_q > 1``) and decode (``s_q == 1``),
and an FP8 cache as well: the per-tensor ``kv_scale`` is a compile-time factor on the
score and on the output, so only the cache's dtype conversion is a separate pass.
``AscendMLAPagedFusedKernel.for_call`` returns ``None`` for every other call, which
keeps this torch path: a non-16-bit query, small head counts and page sizes other than
64.
"""

from __future__ import annotations

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.mla_paged_fused import AscendMLAPagedFusedKernel
from tileops.kernels.attention.call_spec import MLAPagedCall, MLAPagedFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAPagedFwdKernel"]


class AscendMLAPagedFwdKernel(Kernel, MLAPagedFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MLAPagedCall) -> str | None:
        if call.dtype not in (torch.float16, torch.bfloat16):
            return f"serves float16 or bfloat16 queries, got {call.dtype}"
        if call.dim_v <= 0 or call.dim_v > call.dim:
            return "requires 0 < kv_lora_rank <= dim"
        if call.s_q <= 0 or call.heads <= 0:
            return "requires a positive s_q and head count"
        return None

    def __init__(self, call: MLAPagedCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        # The fused specialization compiles on first use, so a caller whose shapes it
        # does not serve (or that never runs on a device) pays nothing for it.
        self._fused = AscendMLAPagedFusedKernel.for_call(call)

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        kv_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        call = self.call
        if self._fused is not None and (
            (kv_cache.dtype == q.dtype and kv_scale is None)
            or kv_cache.dtype == torch.float8_e4m3fn
        ):
            return self._fused.forward(q, kv_cache, block_table, cache_seqlens, kv_scale)
        batch, s_q, heads, dim = q.shape
        dim_v = call.dim_v
        page_size = call.page_size
        scale = dim**-0.5 if call.sm_scale is None else call.sm_scale
        out = torch.empty(batch, s_q, heads, dim_v, dtype=q.dtype, device=q.device)
        lse = torch.empty(batch, s_q, heads, dtype=torch.float32, device=q.device)
        # aclnnIndex rejects FP8 self on NPU; E4M3 values are exact in bfloat16.
        cache = kv_cache
        if cache.dtype == torch.float8_e4m3fn:
            cache = cache.to(torch.bfloat16)
        for b in range(batch):
            length = int(cache_seqlens[b].item())
            if length == 0:
                out[b] = 0
                lse[b] = float("-inf")
                continue
            pages = block_table[b, : -(-length // page_size)].long()
            keys = cache[pages].reshape(-1, dim)[:length].float()
            if kv_scale is not None:
                keys = keys * kv_scale[0]
            scores = torch.einsum("shd,nd->shn", q[b].float(), keys) * scale
            if call.is_causal:
                position = length - s_q + torch.arange(s_q, device=q.device)
                hidden = torch.arange(length, device=q.device)[None, :] > position[:, None]
                scores = scores.masked_fill(hidden[:, None, :], float("-inf"))
            lse[b] = scores.logsumexp(-1)
            out[b] = torch.einsum("shn,nd->shd", scores.softmax(-1), keys[:, :dim_v]).to(q.dtype)
        return out, lse


register_kernel_type("MLAPagedFwdOp", "ascend", AscendMLAPagedFwdKernel)

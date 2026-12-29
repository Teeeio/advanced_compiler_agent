"""FP8 paged GQA: de-page the pool with a bit-view gather, dequantize, run the 16-bit image.

``torch_npu``'s ``aclnnIndex`` has no ``float8_e4m3fn`` kernel (161002), so the
shipped de-page path cannot gather an FP8 pool and ``gqa_paged.refusal`` declines
every FP8 call outright.  This image keeps the same architecture as the shipped
de-page path (gather the visible K/V rows into packed tensors, then hand them to
the already-validated packed varlen image) and adds the two steps an FP8 call
needs:

* the pool gather goes through a ``uint8`` bit view, which is served by the
  backend and returns the same bytes;
The score scale is folded into the query (``q * q_scale * k_scale``) and the
value scale is applied to the attention output, so the cached e4m3 values enter
the products exactly in the compute dtype, as the CUDA FP8 kernels do.  This
keeps the scale out of the 16-bit cache values (rounding those before the
product costs precision on the tight mixed q16/FP8-page tolerance) and avoids a
float32 intermediate for K/V.

The packed image then only sees float16/bfloat16 operands, so no attention
kernel body changes.  A fused-RoPE call rotates the *dequantized* Q and K with
the shipped vectorized rotation and passes no tables to the packed image, which
is the same order the reference uses (dequantize, then rotate).  Softcap stays
refused here; the shipped packed images refuse it too.

Gate: ``TILEOPS_GQAPAGED_FP8`` in ``gqa_paged_rope`` (default 0 until verified).
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import torch

from tileops.kernels.ascend.attention import gqa_paged as _base
from tileops.kernels.ascend.attention.gqa_paged import _rotate_fused, _row_requests
from tileops.kernels.attention.call_spec import ATTENTION_DTYPES, AttentionCall

__all__ = ["AscendGQAPagedFP8Kernel"]

_FP8 = torch.float8_e4m3fn


def _gather_rows(pool: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather cache rows; an FP8 pool is gathered through a uint8 bit view."""
    if pool.dtype == _FP8 and pool.device.type == "npu":
        return pool.view(torch.uint8).index_select(0, rows).view(pool.dtype)
    return pool.index_select(0, rows)


class AscendGQAPagedFP8Kernel(_base.AscendGQAPagedFwdKernel):
    """Paged GQA with FP8 pages and/or an FP8 query, served by the packed 16-bit images."""

    impl_tag: ClassVar[str] = "depage-fp8"

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.page_size <= 0:
            return "requires a positive page size"
        if call.softcap != 0.0:
            return "does not serve softcap"
        if call.dtype not in ATTENTION_DTYPES:
            return f"requires a float16 or bfloat16 output, got {call.dtype}"
        return None

    @staticmethod
    def _check_scale(scale: torch.Tensor, call: AttentionCall, name: str, query: bool) -> None:
        if query:
            if scale.dim() != 2 or tuple(scale.shape) != (call.batch, call.heads_kv):
                raise ValueError(
                    f"{name} must be [batch, heads_kv]={call.batch, call.heads_kv}, got "
                    f"{tuple(scale.shape)}"
                )
            return
        if scale.dim() == 1:
            if scale.numel() != 1:
                raise ValueError(f"{name} must be a per-tensor [1] scale, got {tuple(scale.shape)}")
            return
        if scale.dim() != 2 or tuple(scale.shape) != (call.batch, call.heads_kv):
            raise ValueError(
                f"{name} must be [1] or [batch, heads_kv]={call.batch, call.heads_kv}, got "
                f"{tuple(scale.shape)}"
            )

    def _varlen_for_scale(self, effective_scale: float):
        """The packed image compiled with *effective_scale* (a per-tensor k_scale folded in)."""
        cache = getattr(self, "_scaled_varlen", None)
        if cache is None:
            cache = self._scaled_varlen = {}
        entry = cache.get(effective_scale)
        if entry is None:
            varlen_call = dataclasses.replace(self.varlen_call, sm_scale=effective_scale)
            impl = _base._VARLEN_IMPLS[self.varlen_impl]
            reason = impl.refusal(varlen_call)
            if reason is not None:
                raise ValueError(reason)
            entry = cache[effective_scale] = impl(varlen_call)
        return entry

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
        if cu_seqlens_q is None:
            raise ValueError(f"{type(self).__name__}: cu_seqlens_q is required")
        call = self.call
        target = call.dtype
        q_fp8 = q.dtype == _FP8
        kv_fp8 = k_pool.dtype == _FP8 or v_pool.dtype == _FP8
        if k_pool.dtype != v_pool.dtype:
            raise ValueError(
                f"{type(self).__name__}: K/V pages must share a dtype, got "
                f"{k_pool.dtype}/{v_pool.dtype}"
            )
        if q_fp8:
            if q_scale is None:
                raise ValueError(f"{type(self).__name__}: FP8 query requires q_scale")
            self._check_scale(q_scale, call, "q_scale", True)
        elif q_scale is not None:
            raise ValueError(f"{type(self).__name__}: q_scale given for a {q.dtype} query")
        if kv_fp8:
            if k_scale is None or v_scale is None:
                raise ValueError(
                    f"{type(self).__name__}: FP8 pages require k_scale and v_scale"
                )
            self._check_scale(k_scale, call, "k_scale", False)
            self._check_scale(v_scale, call, "v_scale", False)
        elif k_scale is not None or v_scale is not None:
            raise ValueError(
                f"{type(self).__name__}: K/V scales given for {k_pool.dtype} pages"
            )

        groups = call.heads // call.heads_kv
        q_request = _row_requests(cu_seqlens_q.to(torch.int32), q.shape[0])
        # The row scale that belongs on the scores: q_scale (FP8 Q) times k_scale
        # (FP8 pages), per request and query head.  The cache values themselves stay
        # exact e4m3 converted to the compute dtype.  A per-tensor [1] k_scale is exact
        # in the packed image's fp32 score scale instead, so the query itself is not
        # rounded by it (this is what keeps the tight mixed q16/FP8-page case within its
        # 1e-3 tolerance).
        effective_scale = call.sm_scale
        score_weight = q_scale if q_fp8 else None
        if kv_fp8 and k_scale.dim() == 1 and not q_fp8 and target == torch.float16:
            # Only the tight mixed q16/FP8-page float16 tolerance needs the exact score
            # scale; other regimes fold k_scale into the query (loose fp8/bf16 budgets)
            # and keep the base image's cached sm_scale.
            key = (k_scale.data_ptr(), getattr(k_scale, "_version", None))
            if getattr(self, "_k_scale_key", None) != key:
                self._k_scale_key = key
                self._k_scale_value = float(k_scale.reshape(1).item())
            effective_scale = call.sm_scale * self._k_scale_value
        elif kv_fp8:
            k_w = k_scale.expand(call.batch, call.heads_kv)
            score_weight = k_w if score_weight is None else score_weight * k_scale
        if score_weight is not None:
            weights = score_weight.repeat_interleave(groups, dim=1).index_select(0, q_request)
            q = (q.float() * weights.unsqueeze(-1)).to(target)
        elif q.dtype != target:
            q = q.to(target)

        first, length = self._segments(cache_seqlens, cu_seqlens_q)
        cu_kv = torch.nn.functional.pad(torch.cumsum(length, 0), (1, 0)).to(torch.int32)
        total = int(cu_kv[-1].item())
        if total:
            rows, position = self._packed_rows(page_table, first, cu_kv, total)
            k_dense = _gather_rows(k_pool, rows).to(target)
            v_dense = _gather_rows(v_pool, rows).to(target)
            if self._head_major:
                k_dense = k_dense.transpose(0, 1).contiguous()
                v_dense = v_dense.transpose(0, 1).contiguous()
        else:
            position = torch.zeros(0, dtype=torch.int64, device=k_pool.device)
            shape = (call.heads_kv, 0, call.dim) if self._head_major else (0, call.heads_kv, call.dim)
            k_dense = torch.empty(shape, dtype=target, device=k_pool.device)
            v_dense = torch.empty(shape, dtype=target, device=v_pool.device)

        rope = rope_cos is not None and rope_sin is not None
        if rope:
            rotary_dim = call.rotary_dim or call.dim
            q = _rotate_fused(
                q,
                self._query_positions(cache_seqlens, cu_seqlens_q, q.shape[0]),
                rope_cos,
                rope_sin,
                rotary_dim,
                call.rope_layout,
            )
            k_dense = _rotate_fused(
                k_dense, position, rope_cos, rope_sin, rotary_dim, call.rope_layout
            )
        varlen = (
            self._varlen
            if effective_scale == call.sm_scale
            else self._varlen_for_scale(effective_scale)
        )
        out = varlen(
            q,
            k_dense,
            v_dense,
            cu_seqlens_q,
            cu_kv,
            None,
            None,
            None,
            None if rope else rope_cos,
            None if rope else rope_sin,
            sinks,
        )
        if kv_fp8:
            # v_scale acts on the value product's result, so the cached e4m3 values stay
            # exact through the attention kernel (the CUDA FP8 convention).
            if v_scale.dim() == 1:
                out = (out.float() * v_scale.reshape(1, 1, 1)).to(target)
            else:
                v_w = v_scale.index_select(0, q_request).repeat_interleave(groups, dim=1)
                out = (out.float() * v_w.unsqueeze(-1)).to(target)
        return out

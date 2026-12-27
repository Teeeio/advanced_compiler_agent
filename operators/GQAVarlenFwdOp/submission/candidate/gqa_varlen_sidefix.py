"""Side-fix for GQAVarlenFwdOp: run RoPE and FP8 dequant on device, not eagerly.

``gqa_varlen_v37_kt64.AscendGQAVarlenFwdKernel.forward`` performs two eager
PyTorch preprocessing steps inside the timed op frame before the attention
kernel launches:

* FP8 dequantization (``_dequant``): ``tensor.float() * weights.unsqueeze(-1)
  -> .to(dtype)``, with the per-token request weights built by
  ``repeat_interleave`` from a host-side Python list of cumulative offsets.
* RoPE (``_rotate_input``): a per-request Python loop that clones, widens to
  float32, gathers cos/sin rows, and scatter-writes the rotated channels.

Both are bandwidth-trivial but launch-bound: on the 33-case manifest the
RoPE side costs 0.34-0.62 ms per call and the FP8 side 0.15-0.22 ms, while the
attention kernel itself runs in 0.16-1.34 ms for the same cases. This module
adds an env-gated image that replaces each eager step by ONE device kernel:

* ``_build_rope`` rotates packed Q and K (THD layout) in a single pass. The
  request of a token, and therefore its position, is resolved from
  ``cu_seqlens_q``/``cu_seqlens_kv`` inside the kernel. Both ``neox`` and
  ``interleaved`` layouts, full and partial ``rotary_dim``, are supported.
  Arithmetic matches the eager path bit-for-bit: 16-bit -> float32, explicit
  multiply then subtract/add (no fused multiply-add), float32 -> 16-bit RNE.
* ``_build_dequant`` scales packed FP8 Q/K/V to the kernel's 16-bit dtype in
  one pass, per request and KV head. The result matches the eager
  ``(x.float() * w).to(dtype)`` bit-for-bit.

The attention kernel itself (v37_kt64) is untouched, and so is the default
dispatch: the module only registers when ``TILEOPS_GQAVARLEN_SIDE`` selects it
(see ``tileops/kernels/ascend/__init__.py``). Values:

  unset / "0" : module not imported, default path unchanged
  "rope"      : fuse RoPE only (FP8 still eager)
  "fp8"       : fuse FP8 dequant only (RoPE still eager)
  "1" / "all" : fuse both

``TILEOPS_GQAVARLEN_SIDE_BLOCKS`` (default 64) sets the persistent vector-core
grid of the preparation kernels and ``TILEOPS_GQAVARLEN_SIDE_NT`` (default 8)
caps the tokens each job moves in one DMA (the builder clamps it to the UB
budget). Token positions/requests are derived from ``cu_seqlens`` inside the
kernel, so no eager host-side loop runs per request.
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.gqa_varlen_v37_kt64 import (
    AscendGQAVarlenFwdKernel as _Base,
)
from tileops.kernels.kernel_base import vector_aligned

__all__ = ["AscendGQAVarlenSideFixKernel"]

_SIDE = os.environ.get("TILEOPS_GQAVARLEN_SIDE", "0").strip().lower()
_BLOCKS = int(os.environ.get("TILEOPS_GQAVARLEN_SIDE_BLOCKS", "64"))
_NT = int(os.environ.get("TILEOPS_GQAVARLEN_SIDE_NT", "8"))


def _q_position(tok, CuQ, CuKV, batch):
    """Position of query token *tok*: (kv_len - q_len) + offset inside its request."""
    e = T.int32(0)
    for b in tuple(range(batch)):
        e = T.if_then_else(
            tok >= CuQ[b],
            (CuKV[b + 1] - CuKV[b]) - (CuQ[b + 1] - CuQ[b]) + (tok - CuQ[b]),
            e,
        )
    return e


def _kv_position(tok, CuKV, batch):
    """Position of key/value token *tok*: offset inside its request."""
    e = T.int32(0)
    for b in tuple(range(batch)):
        e = T.if_then_else(tok >= CuKV[b], tok - CuKV[b], e)
    return e


def _request(tok, Cu, batch):
    """Request index of *tok* (contiguous packing: the last request that starts at/before)."""
    e = T.int32(0)
    for b in tuple(range(batch)):
        e = T.if_then_else(tok >= Cu[b], T.int32(b), e)
    return e


@functools.lru_cache(maxsize=64)
def _build_rope(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    cos_dtype: str,
    rotary_dim: int,
    layout: str,
    num_blocks: int,
    nt: int,
):
    """One device kernel rotating packed q and k in place-of-copy.

    Each job owns ``nt`` consecutive tokens of one tensor so a single DMA moves
    a full tile instead of one token (the per-token loop was DMA-latency bound).
    The eager reference computes ``x0*c - x1*s`` / ``x1*c + x0*s`` with separate
    float32 multiply and add/sub ops on 16-bit inputs widened to float32, then
    rounds to 16-bit; the SIMT body keeps that order.
    """
    half = rotary_dim // 2
    interleaved = layout == "interleaved"
    # Keep the tile's UB footprint inside the 216 KiB AIV budget.
    per_token = (heads * dim + heads_kv * dim) * 4 + half * 8
    nt = min(nt, max(1, 200 * 1024 // per_token))
    nt = 1 << (nt.bit_length() - 1)
    total_q = T.dynamic("total_q")
    total_kv = T.dynamic("total_kv")
    max_pos = T.dynamic("max_pos")
    q_threads = min(2048, nt * heads * half)
    k_threads = min(2048, nt * heads_kv * half)
    g_threads = min(1024, max(1, nt * half))
    tail = dim - rotary_dim

    @T.prim_func
    def main(
        Q: T.Tensor((total_q, heads, dim), dtype),
        K: T.Tensor((total_kv, heads_kv, dim), dtype),
        CuQ: T.Tensor((batch + 1,), "int32"),
        CuKV: T.Tensor((batch + 1,), "int32"),
        Cos: T.Tensor((max_pos, half), cos_dtype),
        Sin: T.Tensor((max_pos, half), cos_dtype),
        QOut: T.Tensor((total_q, heads, dim), dtype),
        KOut: T.Tensor((total_kv, heads_kv, dim), dtype),
    ):
        with T.Kernel(num_blocks) as bx:
            q_in = T.alloc_shared((nt, heads, dim), dtype)
            q_out = T.alloc_shared((nt, heads, dim), dtype)
            k_in = T.alloc_shared((nt, heads_kv, dim), dtype)
            k_out = T.alloc_shared((nt, heads_kv, dim), dtype)
            c_ub = T.alloc_shared((nt, half), "float32")
            s_ub = T.alloc_shared((nt, half), "float32")
            q_jobs = T.ceildiv(total_q, nt)
            jobs = q_jobs + T.ceildiv(total_kv, nt)
            for step in T.serial(T.ceildiv(jobs, num_blocks)):
                job = step * num_blocks + bx
                if job < jobs:
                    if job < q_jobs:
                        tok0 = job * nt
                        valid = T.min(nt, total_q - tok0)
                        if valid == nt:
                            T.copy(Q[tok0 : tok0 + nt, :, :], q_in)
                        else:
                            T.copy(Q[tok0 : tok0 + valid, :, :], q_in[:valid, :, :])
                        with T.SimtVF(threads=g_threads):
                            for r, j in T.Parallel(nt, half):
                                tok = tok0 + T.min(r, valid - 1)
                                pos = _q_position(tok, CuQ, CuKV, batch)
                                c_ub[r, j] = T.cast(Cos[pos, j], "float32")
                                s_ub[r, j] = T.cast(Sin[pos, j], "float32")
                        with T.SimtVF(threads=q_threads):
                            for r, h, j in T.Parallel(nt, heads, half):
                                i = 2 * j if interleaved else j
                                k2 = 2 * j + 1 if interleaved else j + half
                                a = T.cast(q_in[r, h, i], "float32")
                                bval = T.cast(q_in[r, h, k2], "float32")
                                cv = c_ub[r, j]
                                sv = s_ub[r, j]
                                q_out[r, h, i] = T.cast(a * cv - bval * sv, dtype)
                                q_out[r, h, k2] = T.cast(bval * cv + a * sv, dtype)
                            if tail > 0:
                                for r, h, j in T.Parallel(nt, heads, tail):
                                    q_out[r, h, rotary_dim + j] = q_in[r, h, rotary_dim + j]
                        if valid == nt:
                            T.copy(q_out, QOut[tok0 : tok0 + nt, :, :])
                        else:
                            T.copy(q_out[:valid, :, :], QOut[tok0 : tok0 + valid, :, :])
                    else:
                        tok0 = (job - q_jobs) * nt
                        valid = T.min(nt, total_kv - tok0)
                        if valid == nt:
                            T.copy(K[tok0 : tok0 + nt, :, :], k_in)
                        else:
                            T.copy(K[tok0 : tok0 + valid, :, :], k_in[:valid, :, :])
                        with T.SimtVF(threads=g_threads):
                            for r, j in T.Parallel(nt, half):
                                tok = tok0 + T.min(r, valid - 1)
                                pos = _kv_position(tok, CuKV, batch)
                                c_ub[r, j] = T.cast(Cos[pos, j], "float32")
                                s_ub[r, j] = T.cast(Sin[pos, j], "float32")
                        with T.SimtVF(threads=k_threads):
                            for r, h, j in T.Parallel(nt, heads_kv, half):
                                i = 2 * j if interleaved else j
                                k2 = 2 * j + 1 if interleaved else j + half
                                a = T.cast(k_in[r, h, i], "float32")
                                bval = T.cast(k_in[r, h, k2], "float32")
                                cv = c_ub[r, j]
                                sv = s_ub[r, j]
                                k_out[r, h, i] = T.cast(a * cv - bval * sv, dtype)
                                k_out[r, h, k2] = T.cast(bval * cv + a * sv, dtype)
                            if tail > 0:
                                for r, h, j in T.Parallel(nt, heads_kv, tail):
                                    k_out[r, h, rotary_dim + j] = k_in[r, h, rotary_dim + j]
                        if valid == nt:
                            T.copy(k_out, KOut[tok0 : tok0 + nt, :, :])
                        else:
                            T.copy(k_out[:valid, :, :], KOut[tok0 : tok0 + valid, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_dequant(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    out_dtype: str,
    num_blocks: int,
    nt: int,
):
    """One device kernel scaling packed FP8 q/k/v into ``out_dtype``.

    Matches the eager ``(tensor.float() * weights).to(dtype)``: exact e4m3 ->
    float32 widening, one float32 multiply by the per-request/per-head scale,
    then round-to-nearest-even to the output dtype. Like ``_build_rope`` each
    job owns ``nt`` tokens so the DMA is one tile per step.
    """
    group = heads // heads_kv
    # q: fp8 in + 16-bit out; k/v: fp8 in + 16-bit out each (two tensors).
    per_token = heads * dim * 3 + heads_kv * dim * 6
    nt = min(nt, max(1, 200 * 1024 // per_token))
    nt = 1 << (nt.bit_length() - 1)
    total_q = T.dynamic("total_q")
    total_kv = T.dynamic("total_kv")
    fp8 = "float8_e4m3fn"
    q_threads = min(2048, nt * heads * dim)
    k_threads = min(2048, nt * heads_kv * dim)
    s_threads = min(1024, max(1, nt * heads_kv))

    @T.prim_func
    def main(
        Q: T.Tensor((total_q, heads, dim), fp8),
        K: T.Tensor((total_kv, heads_kv, dim), fp8),
        V: T.Tensor((total_kv, heads_kv, dim), fp8),
        CuQ: T.Tensor((batch + 1,), "int32"),
        CuKV: T.Tensor((batch + 1,), "int32"),
        QS: T.Tensor((batch, heads_kv), "float32"),
        KS: T.Tensor((batch, heads_kv), "float32"),
        VS: T.Tensor((batch, heads_kv), "float32"),
        QOut: T.Tensor((total_q, heads, dim), out_dtype),
        KOut: T.Tensor((total_kv, heads_kv, dim), out_dtype),
        VOut: T.Tensor((total_kv, heads_kv, dim), out_dtype),
    ):
        with T.Kernel(num_blocks) as bx:
            q_in = T.alloc_shared((nt, heads, dim), fp8)
            q_out = T.alloc_shared((nt, heads, dim), out_dtype)
            k_in = T.alloc_shared((nt, heads_kv, dim), fp8)
            k_out = T.alloc_shared((nt, heads_kv, dim), out_dtype)
            v_in = T.alloc_shared((nt, heads_kv, dim), fp8)
            v_out = T.alloc_shared((nt, heads_kv, dim), out_dtype)
            qs_ub = T.alloc_shared((nt, heads_kv), "float32")
            us_ub = T.alloc_shared((nt, heads_kv), "float32")
            vs_ub = T.alloc_shared((nt, heads_kv), "float32")
            q_jobs = T.ceildiv(total_q, nt)
            jobs = q_jobs + T.ceildiv(total_kv, nt)
            for step in T.serial(T.ceildiv(jobs, num_blocks)):
                job = step * num_blocks + bx
                if job < jobs:
                    if job < q_jobs:
                        tok0 = job * nt
                        valid = T.min(nt, total_q - tok0)
                        if valid == nt:
                            T.copy(Q[tok0 : tok0 + nt, :, :], q_in)
                        else:
                            T.copy(Q[tok0 : tok0 + valid, :, :], q_in[:valid, :, :])
                        with T.SimtVF(threads=s_threads):
                            for r, h in T.Parallel(nt, heads_kv):
                                tok = tok0 + T.min(r, valid - 1)
                                qs_ub[r, h] = QS[_request(tok, CuQ, batch), h]
                        with T.SimtVF(threads=q_threads):
                            for r, h, c in T.Parallel(nt, heads, dim):
                                val = T.cast(q_in[r, h, c], "float32") * qs_ub[r, h // group]
                                q_out[r, h, c] = T.cast(val, out_dtype)
                        if valid == nt:
                            T.copy(q_out, QOut[tok0 : tok0 + nt, :, :])
                        else:
                            T.copy(q_out[:valid, :, :], QOut[tok0 : tok0 + valid, :, :])
                    else:
                        tok0 = (job - q_jobs) * nt
                        valid = T.min(nt, total_kv - tok0)
                        if valid == nt:
                            T.copy(K[tok0 : tok0 + nt, :, :], k_in)
                        else:
                            T.copy(K[tok0 : tok0 + valid, :, :], k_in[:valid, :, :])
                        T.copy(V[tok0 : tok0 + valid, :, :], v_in[:valid, :, :])
                        with T.SimtVF(threads=s_threads):
                            for r, h in T.Parallel(nt, heads_kv):
                                tok = tok0 + T.min(r, valid - 1)
                                req = _request(tok, CuKV, batch)
                                us_ub[r, h] = KS[req, h]
                                vs_ub[r, h] = VS[req, h]
                        with T.SimtVF(threads=k_threads):
                            for r, h, c in T.Parallel(nt, heads_kv, dim):
                                k_out[r, h, c] = T.cast(
                                    T.cast(k_in[r, h, c], "float32") * us_ub[r, h], out_dtype
                                )
                                v_out[r, h, c] = T.cast(
                                    T.cast(v_in[r, h, c], "float32") * vs_ub[r, h], out_dtype
                                )
                        if valid == nt:
                            T.copy(k_out, KOut[tok0 : tok0 + nt, :, :])
                            T.copy(v_out, VOut[tok0 : tok0 + nt, :, :])
                        else:
                            T.copy(k_out[:valid, :, :], KOut[tok0 : tok0 + valid, :, :])
                            T.copy(v_out[:valid, :, :], VOut[tok0 : tok0 + valid, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendGQAVarlenSideFixKernel(_Base):
    """v37_kt64 attention with the eager RoPE / FP8 side moved into kernels.

    Only the preprocessing in ``forward`` differs from the base image; the
    attention specialization and its dispatch are inherited unchanged.
    """

    preferred_over = frozenset({"ascend", "ascend-v16", "ascend-v37kt"})
    impl_tag = "v37kt-sidefix"

    def _rope(self, q, k, cu_q, cu_kv, cos, sin):
        call = self.call
        rotary_dim = call.rotary_dim or call.dim
        fn = _build_rope(
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            self.dtype_str,
            str(cos.dtype).split(".")[-1],
            rotary_dim,
            call.rope_layout,
            _BLOCKS,
            _NT,
        )
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)
        fn(
            q,
            k,
            cu_q.contiguous(),
            cu_kv.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            q_out,
            k_out,
        )
        return q_out, k_out

    def _dequant_kernel(self, q, k, v, cu_q, cu_kv, q_scale, k_scale, v_scale):
        call = self.call
        fn = _build_dequant(
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            self.dtype_str,
            _BLOCKS,
            _NT,
        )
        q_out = torch.empty(q.shape, dtype=self.dtype, device=q.device)
        k_out = torch.empty(k.shape, dtype=self.dtype, device=k.device)
        v_out = torch.empty(v.shape, dtype=self.dtype, device=v.device)
        fn(
            q,
            k,
            v,
            cu_q.contiguous(),
            cu_kv.contiguous(),
            q_scale.contiguous(),
            k_scale.contiguous(),
            v_scale.contiguous(),
            q_out,
            k_out,
            v_out,
        )
        return q_out, k_out, v_out

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor = None,
        k_scale: torch.Tensor = None,
        v_scale: torch.Tensor = None,
        rope_cos: torch.Tensor = None,
        rope_sin: torch.Tensor = None,
        sinks: torch.Tensor = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        call = self.call
        fp8 = q.dtype == torch.float8_e4m3fn
        if fp8:
            if q_scale is None or k_scale is None or v_scale is None:
                raise ValueError(
                    f"{type(self).__name__}: FP8 requires q_scale, k_scale and v_scale"
                )
            if k.dtype != q.dtype or v.dtype != q.dtype:
                raise ValueError(f"{type(self).__name__}: FP8 Q/K/V must share a dtype")
        elif q.dtype != self.dtype or k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(
                f"{type(self).__name__}: expected {self.dtype}, got q={q.dtype} k={k.dtype} v={v.dtype}"
            )
        if tuple(q.shape[1:]) != (call.heads, call.dim):
            raise ValueError(
                f"{type(self).__name__}: q is {tuple(q.shape)}; this specialization "
                f"needs [*]x{call.heads}x{call.dim}"
            )
        if tuple(k.shape[1:]) != (call.heads_kv, call.dim):
            raise ValueError(
                f"{type(self).__name__}: k is {tuple(k.shape)}; this specialization "
                f"needs [*]x{call.heads_kv}x{call.dim}"
            )
        if tuple(v.shape[1:]) != (call.heads_kv, call.dim):
            raise ValueError(
                f"{type(self).__name__}: v is {tuple(v.shape)}; this specialization "
                f"needs [*]x{call.heads_kv}x{call.dim}"
            )
        if tuple(cu_seqlens_q.shape) != (call.batch + 1,) or cu_seqlens_q.dtype != torch.int32:
            raise ValueError(
                f"{type(self).__name__}: cu_seqlens_q must be int32 ({call.batch + 1},)"
            )
        if tuple(cu_seqlens_kv.shape) != (call.batch + 1,) or cu_seqlens_kv.dtype != torch.int32:
            raise ValueError(
                f"{type(self).__name__}: cu_seqlens_kv must be int32 ({call.batch + 1},)"
            )
        if sinks is not None:
            if sinks.dtype != torch.float32 or tuple(sinks.shape) != (call.heads,):
                raise ValueError(
                    f"{type(self).__name__}: sinks must be float32 ({call.heads},), "
                    f"got {sinks.dtype} {tuple(sinks.shape)}"
                )
            self._require_devices(sinks=sinks)
        fuse_fp8 = fp8 and ("fp8" in _SIDE or _SIDE in ("1", "all", "both"))
        fuse_rope = rope_cos is not None and (
            "rope" in _SIDE or _SIDE in ("1", "all", "both")
        )
        if fp8 and not fuse_fp8:
            q = self._dequant(q, q_scale, cu_seqlens_q, True)
            k = self._dequant(k, k_scale, cu_seqlens_kv, False)
            v = self._dequant(v, v_scale, cu_seqlens_kv, False)
        elif fuse_fp8:
            q, k, v = self._dequant_kernel(
                q, k, v, cu_seqlens_q, cu_seqlens_kv, q_scale, k_scale, v_scale
            )
        if rope_cos is not None and not fuse_rope:
            q = self._rotate_input(q, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, True)
            k = self._rotate_input(k, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, False)
        elif fuse_rope:
            q, k = self._rope(q, k, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin)
        sinks_arg = sinks if sinks is not None else torch.zeros(
            call.heads, dtype=torch.float32, device=q.device
        )
        return self._compiled(
            vector_aligned(q),
            vector_aligned(k),
            vector_aligned(v),
            cu_seqlens_q.contiguous(),
            cu_seqlens_kv.contiguous(),
            sinks_arg.contiguous(),
        )


register_kernel_type("GQAVarlenFwdOp", "ascend-v37kt-sidefix", AscendGQAVarlenSideFixKernel)

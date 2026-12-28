"""Ascend dense GQA forward: thin adapter over the tuned Stage-4 kernel body.

The interface and ``AttentionCall`` are the delivery repo's; the arithmetic is the task
artifact's (``gqa_dense_kernel.py``, a verbatim copy of ``perf_opt/GQADenseFwdOp.py``).
The tuned body's dense entry point ``_gqa_dense_ws_kernel`` already builds and compiles
the BSHD dense program for one call shape and returns a callable over ``(q, k, v)``, so
this adapter only maps the interface's call onto it -- it adds no tiling and no fixed
shape.

Scope of this landing: the whole dense region of the op.  The dense body serves
causal/non-causal 16-bit attention with an optional logit softcap over rectangular BSHD
shapes.  The other two capabilities the op declares are composed here, ahead of that
body, instead of being folded into it, so the Stage-4 artifact stays byte-identical:

* fused RoPE: ``_gqa_dense_rope_qk_kernel`` (same module, already validated for these
  shapes) rotates the first ``rotary_dim`` channels of ``q`` at its KV position
  ``i + S_kv - S_q`` and of ``k`` at ``j``, and the dense body runs on the rotated pair;
* FP8 input: ``gqa_dense_prepass.dequant_fp8_rows`` dequantizes each operand by its
  per-KV-head scale into the 16-bit ``out_dtype``, which is exactly what the op's stage 2
  defines, and the dense body runs on those tensors.

A call outside both, or one whose shape the composed programs cannot take, is declined
loudly by ``refusal`` rather than run with guessed semantics.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.gqa_dense_kernel import (
    _gqa_dense_rope_qk_kernel,
    _gqa_dense_ws_kernel,
)
from tileops.kernels.ascend.attention.gqa_dense_prepass import (
    dequant_fp8_rows,
    dequant_unavailable,
)
from tileops.kernels.attention.call_spec import AttentionCall, GQADenseFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQADenseKernel"]

_INPUT_DTYPES = (torch.float16, torch.bfloat16)
_ROPE_LAYOUTS = ("neox", "interleaved")


def _rope_unavailable(call: AttentionCall) -> Optional[str]:
    """Why the fused-rotation program cannot take this call, or ``None``.

    The limits are the rotation program's own (``rope__plan`` in ``gqa_dense_kernel.py``),
    checked here so that a call it would reject is declined at selection time, with a
    reason, instead of raising once the kernel is built.
    """
    if call.rotary_dim <= 0 or call.rotary_dim > call.dim or call.rotary_dim % 2:
        return f"requires 0 < rotary_dim <= D={call.dim} and even, got {call.rotary_dim}"
    if call.dim % 32:
        return "requires a head dimension that is a multiple of 32"
    if call.max_seqlen_q > call.seqlen_kv:
        return "requires S_q <= S_kv"
    if call.max_position < call.seqlen_kv:
        return (
            f"requires a table of at least S_kv={call.seqlen_kv} rows, "
            f"got {call.max_position}"
        )
    if call.rope_layout not in _ROPE_LAYOUTS:
        return f"rope_layout={call.rope_layout!r} is neither neox nor interleaved"
    return None


class AscendGQADenseKernel(Kernel, GQADenseFwdInterface):
    """Ascend dense GQA over BSHD Q/K/V: the tuned one/row-per-head SIMD/cube program."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: AttentionCall) -> Optional[str]:
        """The calls this implementation serves.

        Dense 16-bit BSHD attention, optionally causal, optionally softcapped, with fused
        RoPE and FP8 input composed ahead of the dense body by ``forward``.  A call whose
        shape one of those prepasses cannot take is declined with the limit that fails.
        """
        if call.is_fp8:
            reason = dequant_unavailable(
                call.batch,
                call.max_seqlen_q,
                call.heads,
                call.heads_kv,
                call.dim,
                call.dtype,
            )
            if reason is None:
                reason = dequant_unavailable(
                    call.batch, call.seqlen_kv, call.heads_kv, call.heads_kv, call.dim, call.dtype
                )
            if reason is not None:
                return f"does not serve FP8: {reason}"
        if call.fuse_rope:
            reason = _rope_unavailable(call)
            if reason is not None:
                return f"does not serve fused RoPE: {reason}"
        if call.uses_sliding_window:
            return "does not serve sliding windows"
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16"
        if call.dim <= 0 or call.dim % 16 != 0:
            return "requires a head dimension that is a positive multiple of 16"
        if call.heads_kv <= 0 or call.heads % call.heads_kv != 0:
            return "requires H_kv > 0 and H divisible by H_kv"
        if call.batch <= 0 or call.max_seqlen_q <= 0 or call.seqlen_kv <= 0:
            return "requires positive shapes"
        return super().refusal(call)

    def __init__(self, call: AttentionCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        # The tuned body compiles lazily: importing it must not build a program.
        self._kernel = None
        self._rope = None

    def _program(self):
        """Build (once) the factory's callable over ``(q, k, v)`` for this call shape."""
        if self._kernel is None:
            c = self.call
            self._kernel = _gqa_dense_ws_kernel(
                c.batch,
                c.heads,
                c.heads_kv,
                c.dim,
                c.max_seqlen_q,
                c.seqlen_kv,
                bool(c.is_causal),
                c.sm_scale,
                c.softcap,
                self.dtype,
            )
        return self._kernel

    def _rotation(self):
        """Build (once) the callable over ``(q, k, cos, sin)`` that returns both rotated."""
        if self._rope is None:
            c = self.call
            self._rope = _gqa_dense_rope_qk_kernel(
                c.batch,
                c.heads,
                c.heads_kv,
                c.max_seqlen_q,
                c.seqlen_kv,
                c.dim,
                c.max_position,
                c.rotary_dim,
                c.rope_layout,
                self.dtype,
            )
        return self._rope

    def _dequantize(self, x: torch.Tensor, scale: torch.Tensor, heads: int) -> torch.Tensor:
        """One operand of an FP8 call, dequantized by its ``[B, H_kv]`` scales."""
        return dequant_fp8_rows(
            x,
            scale,
            batch=self.call.batch,
            seqlen=x.shape[1],
            heads=heads,
            heads_kv=self.call.heads_kv,
            out_dtype=self.dtype,
        )

    def _rotate(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Both operands rotated at their KV positions, in the call's dtype."""
        c = self.call
        for name, table in (("rope_cos", rope_cos), ("rope_sin", rope_sin)):
            if table.dtype != self.dtype:
                raise ValueError(f"{name} must be {self.dtype}, got {table.dtype}")
            if tuple(table.shape) != (c.max_position, c.rotary_dim // 2):
                raise ValueError(
                    f"{name} must be [{c.max_position}, {c.rotary_dim // 2}], "
                    f"got {tuple(table.shape)}"
                )
        q_rot, k_rot = self._rotation()(q.reshape(-1), k.reshape(-1), rope_cos, rope_sin)
        return q_rot.view(q.shape), k_rot.view(k.shape)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_scale: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        c = self.call
        # Stage 2 of the op's definition: per-KV-head dequantization, then stage 3:
        # the fused rotation.  Both are prepasses over the dense body below.
        if c.is_fp8:
            if q_scale is None or k_scale is None or v_scale is None:
                raise ValueError("an FP8 call carries q_scale, k_scale and v_scale together")
            q = self._dequantize(q, q_scale, c.heads)
            k = self._dequantize(k, k_scale, c.heads_kv)
            v = self._dequantize(v, v_scale, c.heads_kv)
        elif q_scale is not None or k_scale is not None or v_scale is not None:
            raise ValueError("AscendGQADenseKernel takes FP8 scales only with FP8 input")
        if c.fuse_rope:
            if rope_cos is None or rope_sin is None:
                raise ValueError("a fused-RoPE call carries rope_cos and rope_sin together")
            q, k = self._rotate(q, k, rope_cos, rope_sin)
        elif rope_cos is not None or rope_sin is not None:
            raise ValueError("AscendGQADenseKernel takes RoPE tables only with pos_encoding_mode='rope'")
        expected = (c.batch, c.max_seqlen_q, c.heads, c.dim)
        if tuple(q.shape) != expected:
            raise ValueError(f"q must be {expected}, got {tuple(q.shape)}")
        if tuple(k.shape) != (c.batch, c.seqlen_kv, c.heads_kv, c.dim):
            raise ValueError(
                f"k must be {(c.batch, c.seqlen_kv, c.heads_kv, c.dim)}, got {tuple(k.shape)}"
            )
        if tuple(v.shape) != tuple(k.shape):
            raise ValueError(f"v must be shaped like k, got {tuple(v.shape)}")
        # The tuned body allocates the output (out_idx) and reads q/k/v only.
        return self._program()(q, k, v)


register_kernel_type("GQADenseFwdOp", "ascend", AscendGQADenseKernel)

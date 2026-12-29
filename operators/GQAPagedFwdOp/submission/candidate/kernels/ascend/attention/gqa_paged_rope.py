"""Paged-direct GQAPaged with fused RoPE served by in-kernel K/Q rotation.

The shipped paged-direct images (``gqa_paged_depage``) refuse fused-RoPE calls,
so those calls fall back to the de-page path: ~15 eager kernels gather K/V into
packed tensors and ``npu_rotary_mul`` rotates Q and K before a non-RoPE varlen
image runs.  This image removes both eager rotations and keeps the attention on
the page pool:

  * K is rotated once by a device pass over the page table
    (``gqa_paged_krope.rotate_k_pool`` writes a new pool; memoized while the
    pool/page table/tables are unchanged, the same construction the varlen
    qrope image uses for its cached K pass);
  * Q is rotated inside the attention kernel's own Q load
    (``gqa_varlen_paged_qrope`` / ``gqa_varlen_v35_paged_qrope``, the qrope
    Q-RoPE precedent);
  * the attention kernel is the shipped paged-direct image body, so K/V still
    come straight from the pool via ``page_table`` (no packed copy, no host
    sync).

Prefill bfloat16 keeps the existing v37 fallback: the paged-direct v35p body is
slower than v37 on that dtype, so it is not selected here (measured A/B).

Calls the rope images refuse (page size not dividing the key tile, FP8, softcap,
odd rotary_dim, bf16 prefill) keep the current dispatch chain, so default
behaviour is unchanged unless this image is selected.

Gate: ``GQAPAGED_ROPE_INKERNEL=1`` (default 0).
"""

from __future__ import annotations

import dataclasses
import os
import weakref
from typing import ClassVar

import torch

from tileops.kernels.ascend.attention import gqa_paged as _base
from tileops.kernels.ascend.attention import gqa_paged_depage as _depage
from tileops.kernels.ascend.attention.gqa_paged_krope import rotate_k_pool
from tileops.kernels.ascend.attention.gqa_varlen_paged_qrope import (
    AscendGQAVarlenPagedV15QRoPEKernel as _RopeV15,
)
from tileops.kernels.ascend.attention.gqa_varlen_qrope_simd import (
    AscendGQAVarlenQSimdKernel as _QRopeSimd,
)
from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_qrope import (
    AscendGQAVarlenPagedV35QRoPEKernel as _RopeV35,
)
from tileops.kernels.ascend.attention.nsa_common import calibrated_cube_blocks
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQAPagedRopeKernel"]

# The bf16-prefill rope route de-pages and hands the unrotated tensors + tables to the
# varlen op's Q-RoPE-in-attention image (it rotates Q in its Q load and K through its
# cached K pass).  Registered under a new key, the shipped "v15"/"v19" entries are untouched.
_base._VARLEN_IMPLS["v37q"] = _QRopeSimd

# 2026-12-21: PS-any experiment gate (default 0).  The new ``*_psa`` copies of the
# paged-direct v35p images gather a key tile whose page size does not divide the
# 128-row tile in ``gcd(128, page_size)``-row chunks (one page-fitting DMA per
# chunk), so page_size 48 (qwen-ragged-rope fp16/bf16, qwen3-ragged-odd bf16) stays
# on the page pool instead of de-paging.  Existing gates/default behaviour untouched.
_PS_ANY = os.environ.get("TILEOPS_GQAPAGED_PS_ANY", "0").strip().lower() not in ("", "0")


def _psa_page_misaligned(ps: int) -> bool:
    return not (ps == 128 or (ps < 128 and 64 % ps == 0) or (ps > 128 and ps % 128 == 0))


if _PS_ANY:
    from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_qrope_psa import (
        AscendGQAVarlenPagedV35QRoPEKernel as _PsaV35Q,
    )

    _RopeV35 = _PsaV35Q
    # Non-rope PS=48 stays on the shipped de-page chain: the paged-direct v35p body is
    # 1.444 ms vs 1.004 ms for the v37 de-page on qwen3-ragged-odd bfloat16 (A/B/A,
    # card 4, read-flush), so routing it there is a regression.  The non-rope PS-any
    # copy (gqa_varlen_v35_paged_psa.py) is kept for reference only.

# 2026-12-21: bf16 frozen-reference vector-load gate (default 0).  The paged-direct v35p
# bf16 lcacc path read every row's frozen exponent reference with a 4 B BRC_B32 UB load;
# the float16 static-ref path already loads all row references with one 256 B vector load
# and broadcasts with vselr.  The *_bref copies apply that same bit-exact read to the lcacc
# path; this gate routes causal, no-window, no-sink prefill bf16 through them.
_BREF = os.environ.get("TILEOPS_GQAPAGED_BF16_BREF", "0").strip().lower() not in ("", "0")
if _BREF:
    from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_bref import (
        AscendGQAVarlenPagedV35Kernel as _BrefV35,
    )
    from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_qrope_bref import (
        AscendGQAVarlenPagedV35QRoPEKernel as _BrefV35Q,
    )

    _OrigDepageV35 = _depage._DepageV35

    class _BrefDepageV35:
        """bf16 prefill (non-rope) -> fixed lcacc image; everything else -> shipped image."""

        @staticmethod
        def _pick(call):
            if (
                call.dtype == torch.bfloat16
                and call.is_causal
                and call.window_size_left < 0
                and not call.has_sinks
                and not call.is_fp8
                and not call.fuse_rope
                and _BrefV35.refusal(call) is None
            ):
                return _BrefV35
            return _OrigDepageV35

        @classmethod
        def refusal(cls, call):
            return cls._pick(call).refusal(call)

        def __new__(cls, call):
            return cls._pick(call)(call)

    _depage._DepageV35 = _BrefDepageV35


# 2026-12-21: KT=64 paged-direct image gate (default 0).  With page_size == 64 the
# KT=128 prefill image can only reach K/V through AIV GM->UB->L1 (page_small); the
# *_kt64 copies load the two 64-key pages straight GM->L1 and keep the 128-key
# softmax (two 64-lane halves), so the arithmetic is the shipped image's.
# Serves float16 (rope + non-rope); bf16: rope always (BREF off) and non-rope windowed/sink.
# page_size == 64 prefill only; every other call still picks the
# shipped image (rope: psa/base qrope; non-rope: depage v35 wrapper).
_KT64 = os.environ.get("TILEOPS_GQAPAGED_KT64", "0").strip().lower() not in ("", "0")
if _KT64:
    from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_kt64 import (
        AscendGQAVarlenPagedV35KT64Kernel as _Kt64V35,
    )
    from tileops.kernels.ascend.attention.gqa_varlen_v35_paged_qrope_kt64 import (
        AscendGQAVarlenPagedV35QRoPEKT64Kernel as _Kt64V35Q,
    )

    _OrigRopeV35 = _RopeV35

    class _Kt64RopeV35:
        """page_size-64 rope prefill -> KT=64 direct image; else shipped."""

        @staticmethod
        def _pick(call):
            if (
                call.dtype in (torch.float16, torch.bfloat16)
                and call.page_size == 64
                and _Kt64V35Q.refusal(call) is None
            ):
                return _Kt64V35Q
            return _OrigRopeV35

        @classmethod
        def refusal(cls, call):
            return cls._pick(call).refusal(call)

        def __new__(cls, call):
            return cls._pick(call)(call)

    _RopeV35 = _Kt64RopeV35

    _OrigDepageV35Kt = _depage._DepageV35

    class _Kt64DepageV35:
        """page_size-64 non-rope prefill -> KT=64 direct image; else shipped."""

        @staticmethod
        def _pick(call):
            if (
                call.dtype in (torch.float16, torch.bfloat16)
                and call.page_size == 64
                and _Kt64V35.refusal(call) is None
            ):
                return _Kt64V35
            return _OrigDepageV35Kt

        @classmethod
        def refusal(cls, call):
            return cls._pick(call).refusal(call)

        def __new__(cls, call):
            return cls._pick(call)(call)

    _depage._DepageV35 = _Kt64DepageV35

_IMPL_ENV = "GQAPAGED_ROPE_INKERNEL"
_KROPE_MEMO: dict = {}
_KROPE_MEMO_MAX = 8

# 2026-12-29: FP8 pages/query gate (default 0 until verified).  The shipped rope image,
# the paged-direct images and the base de-page kernel all refuse FP8, so import the new
# de-page FP8 image lazily and route FP8 calls to it before any other decision.
_FP8 = os.environ.get("TILEOPS_GQAPAGED_FP8", "1").strip().lower() not in ("", "0")
if _FP8:
    from tileops.kernels.ascend.attention.gqa_paged_fp8 import (
        AscendGQAPagedFP8Kernel as _FP8Kernel,
    )

# 2026-12-29: softcap gate (default 0 until verified).  The shipped packed images all
# refuse softcap, so a positive softcap call goes to the de-page softcap image, which
# compiles the v15 builder with the softcap term in its SIMD score path.
_SOFTCAP = os.environ.get("TILEOPS_GQAPAGED_SOFTCAP", "1").strip().lower() not in ("", "0")
if _SOFTCAP:
    from tileops.kernels.ascend.attention.gqa_paged_softcap import (
        AscendGQAPagedSoftcapKernel as _SOFTCAPKernel,
    )


def _tensor_version(t):
    try:
        return int(t._version)
    except Exception:
        return -1


class AscendGQAPagedRopeKernel(_depage.AscendGQAPagedDepageKernel):
    """Paged GQA with fused RoPE: rotated K pool + in-kernel Q rotation."""

    impl_tag: ClassVar[str] = "depage-rope"

    @classmethod
    def refusal(cls, call) -> str | None:
        # Selection runs before construction: an FP8 call is served only when the FP8
        # gate is on, and then by the de-page FP8 image rather than any rope/paged-direct
        # image.  All other calls keep the inherited shipped decision.
        if _FP8 and call.is_fp8:
            return _FP8Kernel.refusal(call)
        if _SOFTCAP and call.softcap != 0.0:
            return _SOFTCAPKernel.refusal(call)
        return super().refusal(call)

    def __init__(self, call) -> None:
        self._rope = None
        self._qrope_depage = False
        self._fp8 = None
        self._softcap = None
        if _FP8 and call.is_fp8:
            # The FP8 image owns the packed 16-bit image; this wrapper only delegates.
            self._fp8 = _FP8Kernel(call)
            Kernel.__init__(
                self, device_index=call.device.index if call.device is not None else None
            )
            self.call = call
            self._depage = None
            self._varlen = None
            self._head_major = False
            return
        if _SOFTCAP and call.softcap != 0.0:
            self._softcap = _SOFTCAPKernel(call)
            Kernel.__init__(
                self, device_index=call.device.index if call.device is not None else None
            )
            self.call = call
            self._depage = None
            self._varlen = None
            self._head_major = False
            return
        shipped = _base._varlen_impl_name(call, None)
        image = {"v15": _RopeV15, "v19": _RopeV35}.get(shipped)
        # 2026-12-21: KT=64 must keep priority for page_size==64 bf16 rope calls: BREF's
        # M=64 lcacc image is slower there (llama-8b-rope-prefill bf16 49.7 -> 33.6%).
        if (
            _BREF
            and shipped == "v19"
            and call.dtype == torch.bfloat16
            and not (_KT64 and call.page_size == 64)
        ):
            image = _BrefV35Q
        served = (
            image is not None
            and call.fuse_rope
            and not call.is_fp8
            # v35p bf16 is slower than the v37 de-page fallback on prefill.
            and not (
                shipped == "v19"
                and call.dtype == torch.bfloat16
                and not _BREF
                # KT=64 gate: the rope image serves bf16 page_size-64 prefill.
                and not (_KT64 and call.page_size == 64)
                # PS-any experiment: misaligned page sizes (v35p only) do serve bf16.
                and not (_PS_ANY and _psa_page_misaligned(call.page_size))
            )
            and (call.rotary_dim or call.dim) in (32, 64, 128)
            and image.refusal(call) is None
        )
        # bf16 prefill: the paged-direct v35p body is slow on bf16, so de-page and let the
        # varlen op's Q-RoPE-in-attention image rotate (Q in its Q load, K in its cached
        # pass) instead of the old eager `npu_rotary_mul` rotation.  Windowed calls keep
        # the default route (the packed K positions would start at the truncated begin).
        varlen_call = dataclasses.replace(
            call, page_size=0, max_pages_per_req=0, seqlen_kv=0, empty_kv=False
        )
        bf16_qrope = (
            not served
            and shipped == "v19"
            and call.fuse_rope
            and call.dtype == torch.bfloat16
            and not call.is_fp8
            and call.window_size_left < 0
            and _QRopeSimd.refusal(varlen_call) is None
        )
        if bf16_qrope:
            _base.AscendGQAPagedFwdKernel.__init__(self, call, "v37q")
            self._qrope_depage = True
            return
        if served:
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
            self._rope = image(call)
            self._depage = None
            self._varlen = None
            self.varlen_call = call
            return
        # Not a call the rope images serve: keep the current dispatch chain, including the
        # bf16-prefill -> v37 swap of gqa_paged_bf16_fallback (same decision, applied to
        # this instance because the registered class is this one).
        shipped = _base._varlen_impl_name(call, None)
        image = {"v15": _depage._DepageV15, "v19": _depage._DepageV35}.get(shipped)
        direct = image is not None and not call.fuse_rope and image.refusal(call) is None
        if os.environ.get("TILEOPS_GQAPAGED_BF16_FALLBACK", "0").strip().lower() not in (
            "",
            "0",
        ):
            from tileops.kernels.ascend.attention.gqa_paged_bf16_fallback import _V37

            varlen_call = dataclasses.replace(
                call, page_size=0, max_pages_per_req=0, seqlen_kv=0, empty_kv=False
            )
            if (
                not direct
                and call.dtype == torch.bfloat16
                and shipped == "v19"
                and not call.is_fp8
                and _V37.refusal(varlen_call) is None
            ):
                _base.AscendGQAPagedFwdKernel.__init__(self, call, "v37")
                self._depage = None
                return
        _depage.AscendGQAPagedDepageKernel.__init__(self, call)

    def _k_pool_rotated(self, k_pool, page_table, cache_seqlens, rope_cos, rope_sin):
        """Rotate the pool once per unchanged input set (weakref + version memo)."""
        call = self.call
        # The op hands the pool as a fresh ``flatten`` view every call, so key the pool
        # on its base storage + version (identity of the view would always miss).
        kp_base = k_pool._base if k_pool._base is not None else k_pool
        inputs = (kp_base, page_table, cache_seqlens, rope_cos, rope_sin)
        key = (
            "kpool-rope",
            call.batch,
            call.heads_kv,
            call.dim,
            call.page_size,
            call.max_pages_per_req,
            call.rotary_dim,
            call.rope_layout,
            kp_base.data_ptr(),
            tuple(id(t) for t in inputs[1:]),
        )
        entry = _KROPE_MEMO.get(key)
        if entry is not None:
            refs, versions, out = entry
            if all(
                r() is t and _tensor_version(t) == v
                for r, t, v in zip(refs, inputs, versions)
            ):
                return out
        out = rotate_k_pool(
            call, k_pool, page_table, cache_seqlens, rope_cos, rope_sin, calibrated_cube_blocks()
        )
        _KROPE_MEMO[key] = (
            tuple(weakref.ref(t) for t in inputs),
            tuple(_tensor_version(t) for t in inputs),
            out,
        )
        while len(_KROPE_MEMO) > _KROPE_MEMO_MAX:
            _KROPE_MEMO.pop(next(iter(_KROPE_MEMO)))
        return out

    def _forward_qrope_depage(
        self,
        q,
        k_pool,
        v_pool,
        cache_seqlens,
        page_table,
        cu_seqlens_q,
        rope_cos,
        rope_sin,
        sinks,
    ):
        """De-page K/V, then let the varlen Q-RoPE image rotate (no eager rotation)."""
        first, length = self._segments(cache_seqlens, cu_seqlens_q)
        cu_kv = torch.nn.functional.pad(torch.cumsum(length, 0), (1, 0)).to(torch.int32)
        total = int(cu_kv[-1].item())
        if total:
            rows, position = self._packed_rows(page_table, first, cu_kv, total)
            k_dense, v_dense = self._packed_kv(k_pool, v_pool, rows, total)
        else:
            k_dense = k_pool[:0]
            v_dense = v_pool[:0]
        return self._varlen(
            q,
            k_dense,
            v_dense,
            cu_seqlens_q,
            cu_kv,
            None,
            None,
            None,
            rope_cos,
            rope_sin,
            sinks,
        )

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
        if getattr(self, "_fp8", None) is not None:
            return self._fp8(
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
        if getattr(self, "_softcap", None) is not None:
            return self._softcap(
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
        if getattr(self, "_qrope_depage", False):
            if cu_seqlens_q is None:
                raise ValueError(f"{type(self).__name__}: cu_seqlens_q is required")
            if rope_cos is None or rope_sin is None:
                raise ValueError(f"{type(self).__name__}: rope_cos/rope_sin are required")
            return self._forward_qrope_depage(
                q, k_pool, v_pool, cache_seqlens, page_table, cu_seqlens_q, rope_cos, rope_sin, sinks
            )
        if self._rope is not None:
            if cu_seqlens_q is None:
                raise ValueError(f"{type(self).__name__}: cu_seqlens_q is required")
            if q_scale is not None or k_scale is not None or v_scale is not None:
                raise ValueError(f"{type(self).__name__}: does not serve FP8 pages yet")
            if rope_cos is None or rope_sin is None:
                raise ValueError(f"{type(self).__name__}: rope_cos/rope_sin are required")
            if rope_cos.dtype != q.dtype or rope_sin.dtype != q.dtype:
                raise ValueError(
                    f"{type(self).__name__}: rope tables must match q ({q.dtype}), got "
                    f"{rope_cos.dtype}/{rope_sin.dtype}"
                )
            k_rot = self._k_pool_rotated(
                k_pool, page_table, cache_seqlens, rope_cos, rope_sin
            )
            return self._rope(
                q,
                k_rot,
                v_pool,
                cu_seqlens_q,
                cache_seqlens,
                page_table,
                sinks,
                rope_cos,
                rope_sin,
            )
        return _depage.AscendGQAPagedDepageKernel.forward(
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

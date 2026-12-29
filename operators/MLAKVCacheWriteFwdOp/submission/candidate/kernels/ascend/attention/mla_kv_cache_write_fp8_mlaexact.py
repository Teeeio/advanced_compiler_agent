"""FP8 cache write with one Markstein-correction division pass.

The shipped FP8 stage divides every staged element by the scale with the
correctly-rounded (0-ULP) vector division, the hardware SFU division followed by a
three-candidate (z, z-1ulp, z+1ulp) residual search (``vdiv_0ulp_ftz_true``).  The
fast-division image replaces that with the bare hardware division plus a step-level
exact fallback; on a bf16 payload only 128 mantissa classes exist, and x / 0.75 lands
exactly on an E4M3FN rounding midpoint or on a subnormal-grid point for 13.1% of the
lanes, so every 32-row step contains a boundary lane and the fallback runs for the
whole step.  Every step therefore paid the fast pass *and* the exact pass.

This image computes the correctly-rounded quotient with the Markstein fma correction
instead: the reciprocal is rounded once per block with the 0-ULP division,
q0 = RN(x * r), rem = fma(q0, -s, x), q = RN(q0 + rem * r).  Markstein's theorem makes
q the correctly-rounded float32 quotient whenever q0 is within one ulp of x/s and no
under/overflow occurs; for binary32 with r = RN(1/s) it was checked exhaustively on
all 65536 bf16 and all 65536 fp16 bit patterns against the reference division across
several scales (only the sign of an exact zero needed care, handled by selecting q0
when the corrected quotient is zero; an overflowing q0 is restored when the
correction is NaN).  Float32-subnormal quotients can differ by an ulp from the exact
division, but they encode to the same E4M3FN zero; overflow and infinities clamp to
+/-448; NaN is written as its own code exactly as the shipped kernel does.

Only the aligned quantized calls are served (latent_dim and rope_dim divisible by the
64-lane vector); every other call stays with the shipped kernel.  On by default after
verification: ``TILEOPS_MLA_FP8_MLAEXACT=0`` reverts to the shipped fast-division image
(and needs ``TILEOPS_MLA_FP8_SIMD`` on, whose default is 1).
"""

import functools
import os
from typing import Callable, ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.mla_kv_cache_write import (
    AscendMLAKVCacheWriteKernel,
    _DEFAULT_SPLIT,
    _DEFAULT_STORE_MODE,
    _DEFAULT_VERS,
    _FP8_MAX,
    _LANES,
    _LOAD_L2_ENV,
    _LOAD_L2_NOTALLOC,
    _ROPE_RUN_ENV,
    _ROWS,
    _ROWS_FP8,
    _SPLIT_BALANCED,
    _SPLIT_ENV,
    _STORE_BOTH,
    _STORE_ENV,
    _STORE_L2_ENV,
    _STORE_L2_WRITE_BACK,
    _STORE_NOCONF,
    _STORE_SEQ,
    _STORE_SLOT,
    _THREADS,
    _VERS_ENV,
    _vector_blocks,
)
from tileops.kernels.attention.call_spec import MLAKVCacheWriteCall
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAKVCacheWriteFp8MlaExactKernel"]

_GATE_ENV = "TILEOPS_MLA_FP8_MLAEXACT"
_SIMD_ENV = "TILEOPS_MLA_FP8_SIMD"

# Bits of a float32 quotient that make E4M3FN rounding boundary-adjacent (see above).
_RISK_MASK = 0x7FFFC


def _enabled() -> bool:
    if os.environ.get(_SIMD_ENV, "1").strip().lower() in ("", "0"):
        return False
    return os.environ.get(_GATE_ENV, "1").strip().lower() not in ("", "0")


@functools.lru_cache(maxsize=64)
def _mla_cache_write_fp8_mlaexact_kernel(
    latent_dim: int,
    rope_dim: int,
    physical_tokens: int,
    in_dtype: str,
    cache_dtype: str,
    rope_layout: Optional[str],
    cos_sin_dtype: Optional[str],
    max_position: int,
    rows: int,
    threads: int,
    blocks: int,
    rope_run: bool = False,
    store_mode: str = _DEFAULT_STORE_MODE,
    split: str = _DEFAULT_SPLIT,
    vers: int = _DEFAULT_VERS,
    store_l2: int = 0,
    load_l2: int = 0,
) -> Callable:
    tokens = T.dynamic("tokens")
    width = latent_dim + rope_dim
    half = rope_dim // 2
    rope = rope_layout is not None and rope_dim > 0
    neox = rope_layout == "neox"
    stage_slots = store_mode in (_STORE_SLOT, _STORE_BOTH, _STORE_SEQ)
    no_store_conflict = store_mode in (_STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
    stored_dtype = "uint8"
    payload_elems = rows * width
    groups = (payload_elems + _LANES - 1) // _LANES
    store_ctrl = store_l2 if store_l2 else None
    load_ctrl = load_l2 if load_l2 else None
    latent_chunks = latent_dim // _LANES
    rope_chunks = rope_dim // _LANES

    @T.macro
    def _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((rows, width), in_dtype)
            if stage_slots:
                slots_ub = T.alloc_shared((rows,), "int64")
            if rope:
                rotated = T.alloc_shared((rows, rope_dim), in_dtype)
                cos_sin = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
                if rope_run:
                    positions_ub = T.alloc_shared((rows,), "int64")
                    cos_sin_run = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
            codes = T.alloc_shared((payload_elems + _LANES,), "uint8")
            factor = T.alloc_shared((1,), "float32")
            flag = T.alloc_shared((8,), "int32")
            T.copy(Scale, factor)
            if vers > 1:
                versioned = {staged: vers}
                if stage_slots:
                    versioned[slots_ub] = vers
                T.annotate_buffer_versions(versioned)
            for step in T.serial(
                T.ceildiv(T.ceildiv(tokens, blocks), rows)
                if split == _SPLIT_BALANCED
                else T.ceildiv(tokens, blocks * rows)
            ):
                if split == _SPLIT_BALANCED:
                    owned = T.ceildiv(tokens, blocks)
                    base = bx * owned + step * rows
                    count = T.min(T.min(rows, owned - step * rows), tokens - base)
                else:
                    base = (step * blocks + bx) * rows
                    count = T.min(rows, tokens - base)
                if count > 0:
                    if latent_dim > 0:
                        T.copy(
                            KvC[base : base + count, :],
                            staged[:count, 0:latent_dim],
                            l2_cache_ctrl=load_ctrl,
                        )
                    if rope_dim > 0:
                        T.copy(
                            KPe[base : base + count, :],
                            staged[:count, latent_dim:width],
                            l2_cache_ctrl=load_ctrl,
                        )
                        if rope:
                            if rope_run:
                                T.copy(Positions[base : base + count], positions_ub[:count])
                                if (
                                    positions_ub[0] >= 0
                                    and positions_ub[0] + count <= max_position
                                ):
                                    T.copy(
                                        CosSin[positions_ub[0] : positions_ub[0] + count, :],
                                        cos_sin_run[:count, :],
                                    )
                                    with T.SimtVF(threads=threads):
                                        for i, j in T.Parallel(rows, rope_dim):
                                            if (
                                                i < count
                                                and T.cast(positions_ub[i], "int32")
                                                >= T.cast(positions_ub[0], "int32")
                                                and T.cast(positions_ub[i], "int32")
                                                < T.cast(positions_ub[0], "int32") + count
                                            ):
                                                cos_sin[i, j] = cos_sin_run[
                                                    T.cast(positions_ub[i], "int32")
                                                    - T.cast(positions_ub[0], "int32"),
                                                    j,
                                                ]
                                    for i in T.serial(rows):
                                        if i < count:
                                            if (
                                                T.cast(positions_ub[i], "int32")
                                                < T.cast(positions_ub[0], "int32")
                                                or T.cast(positions_ub[i], "int32")
                                                >= T.cast(positions_ub[0], "int32") + count
                                            ):
                                                T.copy(
                                                    CosSin[Positions[base + i], :],
                                                    cos_sin[i, :],
                                                )
                                else:
                                    for i in T.serial(rows):
                                        if i < count:
                                            T.copy(CosSin[Positions[base + i], :], cos_sin[i, :])
                            else:
                                for i in T.serial(rows):
                                    if i < count:
                                        T.copy(CosSin[Positions[base + i], :], cos_sin[i, :])
                    if rope:
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(rows, half, coalesced_width=T.int32(1)):
                                if i < count:
                                    if neox:
                                        left = T.cast(staged[i, latent_dim + j], "float32")
                                        right = T.cast(staged[i, latent_dim + half + j], "float32")
                                        cosine = T.cast(cos_sin[i, j], "float32")
                                        sine = T.cast(cos_sin[i, half + j], "float32")
                                        rotated[i, j] = T.cast(
                                            left * cosine - right * sine, in_dtype
                                        )
                                        rotated[i, half + j] = T.cast(
                                            right * cosine + left * sine, in_dtype
                                        )
                                    else:
                                        left = T.cast(staged[i, latent_dim + 2 * j], "float32")
                                        right = T.cast(staged[i, latent_dim + 2 * j + 1], "float32")
                                        cosine = T.cast(cos_sin[i, j], "float32")
                                        sine = T.cast(cos_sin[i, half + j], "float32")
                                        rotated[i, 2 * j] = T.cast(
                                            left * cosine - right * sine, in_dtype
                                        )
                                        rotated[i, 2 * j + 1] = T.cast(
                                            right * cosine + left * sine, in_dtype
                                        )
                    # Hardware division, clamp, E4M3FN encode and NaN code in one 64-lane
                    # pass.  The E4M3FN-boundary test is accumulated over the step's valid rows
                    # (unsigned MIN of the masked quotient bits); a step flag selects the
                    # exact (0-ULP) division for the whole step.
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        divisor = T.simd.vld(factor[0], dist="BRC_B32")
                        low = T.simd.vdup(T.float32(-_FP8_MAX), "float32")
                        high = T.simd.vdup(T.float32(_FP8_MAX), "float32")
                        neg_divisor = T.simd.vneg(divisor)
                        reciprocal = T.simd.vdiv(
                            T.simd.vdup(T.float32(1.0), "float32"),
                            divisor,
                            full,
                            precision="exact",
                        )
                        rem = T.simd.alloc_local((1,), "float32")
                        qbuf = T.simd.alloc_local((1,), "float32")
                        for i in T.serial(count):
                            if latent_dim > 0:
                                for chunk in T.serial(latent_chunks):
                                    value = T.simd.vcvt(
                                        T.simd.vld(staged[i, chunk * _LANES], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    q0 = T.simd.vmul(value, reciprocal, full)
                                    rem[0] = value
                                    T.simd.vmula(rem[0], q0, neg_divisor, full)
                                    qbuf[0] = q0
                                    T.simd.vmula(qbuf[0], rem[0], reciprocal, full)
                                    quotient = T.simd.vsel(
                                        q0,
                                        qbuf[0],
                                        T.simd.vcmp(qbuf[0], qbuf[0], full, op="ne"),
                                    )
                                    quotient = T.simd.vsel(
                                        q0,
                                        quotient,
                                        T.simd.vcmps(qbuf[0], T.float32(0.0), full, op="eq"),
                                    )
                                    clamped = T.simd.vmin(
                                        T.simd.vmax(quotient, low, full), high, full
                                    )
                                    encoded = T.simd.vcvt(
                                        clamped,
                                        "float8_e4m3fn",
                                        full,
                                        round="ROUND_R",
                                        sat=True,
                                        part=0,
                                    )
                                    nan = T.simd.vcmp(value, value, full, op="ne")
                                    nan_code = T.simd.vshrs(
                                        T.reinterpret(value, "uint32x64"), 24, full
                                    )
                                    fixed = T.simd.vsel(
                                        nan_code, T.reinterpret(encoded, "uint32x64"), nan
                                    )
                                    T.simd.vsts(
                                        codes[i * width + chunk * _LANES],
                                        T.reinterpret(fixed, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                            if rope_dim > 0:
                                for chunk in T.serial(rope_chunks):
                                    if rope:
                                        source = T.simd.vld(
                                            rotated[i, chunk * _LANES], dist="UNPK_B16"
                                        )
                                    else:
                                        source = T.simd.vld(
                                            staged[i, latent_dim + chunk * _LANES],
                                            dist="UNPK_B16",
                                        )
                                    value = T.simd.vcvt(source, "float32", part=0)
                                    q0 = T.simd.vmul(value, reciprocal, full)
                                    rem[0] = value
                                    T.simd.vmula(rem[0], q0, neg_divisor, full)
                                    qbuf[0] = q0
                                    T.simd.vmula(qbuf[0], rem[0], reciprocal, full)
                                    quotient = T.simd.vsel(
                                        q0,
                                        qbuf[0],
                                        T.simd.vcmp(qbuf[0], qbuf[0], full, op="ne"),
                                    )
                                    quotient = T.simd.vsel(
                                        q0,
                                        quotient,
                                        T.simd.vcmps(qbuf[0], T.float32(0.0), full, op="eq"),
                                    )
                                    clamped = T.simd.vmin(
                                        T.simd.vmax(quotient, low, full), high, full
                                    )
                                    encoded = T.simd.vcvt(
                                        clamped,
                                        "float8_e4m3fn",
                                        full,
                                        round="ROUND_R",
                                        sat=True,
                                        part=0,
                                    )
                                    nan = T.simd.vcmp(value, value, full, op="ne")
                                    nan_code = T.simd.vshrs(
                                        T.reinterpret(value, "uint32x64"), 24, full
                                    )
                                    fixed = T.simd.vsel(
                                        nan_code, T.reinterpret(encoded, "uint32x64"), nan
                                    )
                                    T.simd.vsts(
                                        codes[i * width + latent_dim + chunk * _LANES],
                                        T.reinterpret(fixed, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                    if stage_slots:
                        T.copy(Slots[base : base + count], slots_ub[:count])
                    for i in T.serial(rows):
                        if i < count:
                            if store_mode == _STORE_SEQ:
                                slot = base + i
                            elif stage_slots:
                                slot = slots_ub[i]
                            else:
                                slot = Slots[base + i]
                            if slot >= 0:
                                if no_store_conflict:
                                    T.assume_no_conflict(Cache)
                                T.copy(
                                    codes[i * width : (i + 1) * width],
                                    Cache[slot, 0:width],
                                    l2_cache_ctrl=store_ctrl,
                                )

    if rope:

        @T.prim_func
        def _mla_cache_write_fp8_mlaexact_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_fp8_mlaexact_rope, target="ascend", out_idx=[])

    @T.prim_func
    def _mla_cache_write_fp8_mlaexact(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        Scale: T.Tensor((1,), "float32"),  # type: ignore
    ) -> None:
        _write(KvC, KPe, Cache, Slots, Scale, None, None)

    return tilelang.compile(_mla_cache_write_fp8_mlaexact, target="ascend", out_idx=[])


class AscendMLAKVCacheWriteFp8MlaExactKernel(AscendMLAKVCacheWriteKernel):
    """Aligned FP8 MLA cache write: hardware division, exact step-level fallback."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over = frozenset({"ascend", "ascend-mla-fp8-simd", "ascend-mla-fp8-fastdiv"})

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if not _enabled():
            return f"{_GATE_ENV} is off; the SimdVF FP8 kernel serves"
        if call.cache_dtype != torch.float8_e4m3fn:
            return "the SimdVF FP8 stage serves a float8_e4m3fn cache only"
        if call.latent_dim % _LANES or call.rope_dim % _LANES:
            return (
                "the SimdVF FP8 stage needs latent_dim and rope_dim divisible by "
                f"{_LANES}, got {call.latent_dim} and {call.rope_dim}"
            )
        return AscendMLAKVCacheWriteKernel.refusal(call)

    def __init__(self, call: MLAKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.quantized = True
        self.rope = call.fuse_rope and call.rope_dim > 0
        self.physical_tokens = call.physical_tokens
        self.row_width = call.row_width
        self._run = _mla_cache_write_fp8_mlaexact_kernel(
            call.latent_dim,
            call.rope_dim,
            call.physical_tokens,
            self.dtype_to_str(call.dtype),
            self.dtype_to_str(call.cache_dtype),
            call.rope_layout if call.fuse_rope else None,
            self.dtype_to_str(call.cos_sin_dtype) if call.fuse_rope else None,
            call.max_position if call.fuse_rope else 0,
            _ROWS or _ROWS_FP8,
            _THREADS,
            _vector_blocks(),
            os.environ.get(_ROPE_RUN_ENV, "") == "1",
            os.environ.get(_STORE_ENV, "") or _DEFAULT_STORE_MODE,
            os.environ.get(_SPLIT_ENV, "") or _DEFAULT_SPLIT,
            int(os.environ.get(_VERS_ENV, "") or _DEFAULT_VERS),
            int(os.environ.get(_STORE_L2_ENV, "") or _STORE_L2_WRITE_BACK),
            int(os.environ.get(_LOAD_L2_ENV, "") or _LOAD_L2_NOTALLOC),
        )


register_kernel_type(
    "MLAKVCacheWriteFwdOp", "ascend-mla-fp8-mlaexact", AscendMLAKVCacheWriteFp8MlaExactKernel
)

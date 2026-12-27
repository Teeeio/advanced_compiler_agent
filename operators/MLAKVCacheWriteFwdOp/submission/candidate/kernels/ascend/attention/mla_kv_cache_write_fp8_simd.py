"""FP8 cache write with one 64-lane SimdVF stage replacing the two element-wise SimtVF passes.

The shipped FP8 kernel divides the staged row by the scale, clamps to the E4M3FN range, encodes
it and rewrites NaN's own code with three element-wise passes over the whole row buffer; two of
them are SimtVF, which on this core costs about 7.4 beats per instruction and measured ~8.4 us per
step (32 rows x 576) on its own.  This image keeps the shipped DMA plan but computes the quotient,
the clamp, the encode and the NaN code in one SimdVF pass per 64 columns, with no float32
quotient buffer.  The value's sign and NaN test are read from the source value (as the shipped
kernel does), and the NaN code is its top byte (`bits >> 24`), which is 0x7f / 0xff for the two
NaN signs.

Only the aligned quantized calls are served (latent_dim and rope_dim divisible by the 64-lane
vector); every other call stays with the shipped kernel.  Off by default:
``TILEOPS_MLA_FP8_SIMD=1`` enables this image.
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

__all__ = ["AscendMLAKVCacheWriteFp8SimdKernel"]

_GATE_ENV = "TILEOPS_MLA_FP8_SIMD"


def _enabled() -> bool:
    return os.environ.get(_GATE_ENV, "0").strip().lower() not in ("", "0")


@functools.lru_cache(maxsize=64)
def _mla_cache_write_fp8_simd_kernel(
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
                    # Quotient, clamp, E4M3FN encode and NaN code in one 64-lane pass.
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        divisor = T.simd.vld(factor[0], dist="BRC_B32")
                        low = T.simd.vdup(T.float32(-_FP8_MAX), "float32")
                        high = T.simd.vdup(T.float32(_FP8_MAX), "float32")
                        if latent_dim > 0:
                            for i in T.serial(rows):
                                for chunk in T.serial(latent_chunks):
                                    value = T.simd.vcvt(
                                        T.simd.vld(staged[i, chunk * _LANES], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    quotient = T.simd.vmin(
                                        T.simd.vmax(
                                            T.simd.vdiv(value, divisor, full, precision="exact"),
                                            low,
                                            full,
                                        ),
                                        high,
                                        full,
                                    )
                                    encoded = T.simd.vcvt(
                                        quotient,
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
                            for i in T.serial(rows):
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
                                    quotient = T.simd.vmin(
                                        T.simd.vmax(
                                            T.simd.vdiv(value, divisor, full, precision="exact"),
                                            low,
                                            full,
                                        ),
                                        high,
                                        full,
                                    )
                                    encoded = T.simd.vcvt(
                                        quotient,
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
        def _mla_cache_write_fp8_simd_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_fp8_simd_rope, target="ascend", out_idx=[])

    @T.prim_func
    def _mla_cache_write_fp8_simd(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        Scale: T.Tensor((1,), "float32"),  # type: ignore
    ) -> None:
        _write(KvC, KPe, Cache, Slots, Scale, None, None)

    return tilelang.compile(_mla_cache_write_fp8_simd, target="ascend", out_idx=[])


class AscendMLAKVCacheWriteFp8SimdKernel(AscendMLAKVCacheWriteKernel):
    """Aligned FP8 MLA cache write: quotient/encode/NaN in one 64-lane SimdVF pass."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if not _enabled():
            return f"{_GATE_ENV} is off; the shipped kernel serves"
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
        self._run = _mla_cache_write_fp8_simd_kernel(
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


register_kernel_type("MLAKVCacheWriteFwdOp", "ascend-mla-fp8-simd", AscendMLAKVCacheWriteFp8SimdKernel)

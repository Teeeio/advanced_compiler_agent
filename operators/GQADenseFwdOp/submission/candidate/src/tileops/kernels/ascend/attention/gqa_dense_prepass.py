"""Ascend FP8 (e4m3) -> 16-bit dequantization prepass for dense GQA forward.

``GQADenseFwdOp``'s FP8 call dequantizes each of $Q$/$K$/$V$ by one scale per batch
entry and KV head, then runs ordinary 16-bit attention (``ops/attention/gqa/dense.py``
stages 2-4).  The tuned dense body (``gqa_dense_kernel.py``) has no FP8 load path, and
adding one would touch a 3k-line Stage-4 artifact shared by the 26 non-FP8 manifest
cases; this module is the prepass the adapter composes instead, so the dense body stays
byte-identical.

Semantics are the reference's, not an approximation: ``workloads/attention/gqa/dense.py``
forms ``(x.to(out_dtype).float() * scale).to(out_dtype)``, i.e. the FP8 code is exact in
the 16-bit type and the scale multiplies in FP32 before one round-to-nearest-even.  E4M3FN
values are exact in float16/bfloat16 (3 mantissa bits, exponent in [-9, 8]), so the decode
below is exact and the kernel reproduces the reference bitwise (measured: ``max_abs=0`` on
both 16-bit types, see ``team/lixing/work/landing/gqa_missing3_report.md``).

The load/convert/store idiom (``UNPK4_B8`` -> ``vcvt`` float32 -> ``BRC_B32`` broadcast
scale -> ``vcvt`` 16-bit -> ``PK_B32``) is the one the in-tree FP8 KV-cache decoder
already uses (``mla_decode.py``), so it is a verified path on this toolchain.

Round-7 note: the original prepass assigned one 128-byte row per task, so the copy
engine ran 56-core passes of single-row GM<->UB copies (127 us on the manifest fp8
case, 90 % MTE2-ratio, 5 % vector).  The repaired factory batches a contiguous
``P * heads`` row block (``P`` positions, all heads) per task: every task becomes one
multi-KB contiguous load/store while the per-row scale stays one broadcast register
per (position, head) and the vector math is unchanged.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

__all__ = ["dequant_fp8_rows", "dequant_row_count", "dequant_unavailable"]

_TL_DTYPE = {torch.float16: "float16", torch.bfloat16: "bfloat16"}

# Vector lanes per UNPK4_B8 group: 64 bytes of FP8 become 64 float32 lanes.
_GROUP = 64
# Vector cores, as in the rest of this family.
_CORES = 56
# UB budget for the per-task raw (uint8) + dequantized (16-bit) row block.
_BLOCK_UB_BYTES = 96 * 1024
_MAX_SCALE_ELEMS = 1024


def dequant_unavailable(batch, seqlen, heads, heads_kv, dim, out_dtype):
    """Why this call cannot go through the prepass, or ``None``."""
    if out_dtype not in _TL_DTYPE:
        return "requires a float16 or bfloat16 out_dtype for its FP8 input"
    if heads_kv <= 0 or heads % heads_kv:
        return "requires H_kv > 0 and H divisible by H_kv"
    if dim <= 0 or dim % _GROUP:
        return f"requires a head dimension that is a positive multiple of {_GROUP}"
    if batch <= 0 or seqlen <= 0 or heads <= 0:
        return "requires positive shapes"
    return None


def dequant_row_count(batch, seqlen, heads):
    """Rows of the dequantized tensor: one per ``(batch, position, head)``."""
    return batch * seqlen * heads


def _divisors(n):
    small, large = [], []
    i = 1
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:
                large.append(n // i)
        i += 1
    return small + large[::-1]


def _choose_positions(batch, seqlen, heads, dim):
    """Positions per task: the largest divisor of ``seqlen`` that keeps >= _CORES tasks
    and fits the UB block budget; falls back to 1 position per task."""
    # bytes per row: 1 (raw) + elem size 2 (output) = 3 * dim
    max_rows = max(heads, _BLOCK_UB_BYTES // (3 * dim))
    max_p = max(1, max_rows // heads)
    best = 1
    for p in _divisors(seqlen):
        if p > max_p:
            continue
        tasks = batch * (seqlen // p)
        if tasks < min(_CORES, batch * seqlen):
            continue
        best = p
    return best


@functools.lru_cache(maxsize=32)
def _build(batch, seqlen, heads, heads_kv, dim, out_dtype):
    dt = _TL_DTYPE[out_dtype]
    rows = dequant_row_count(batch, seqlen, heads)
    groups = heads // heads_kv
    # ---- batched block kernel (round-7) -----------------------------------
    if batch * heads_kv <= _MAX_SCALE_ELEMS:
        P = _choose_positions(batch, seqlen, heads, dim)
        R = P * heads
        pos_blocks = seqlen // P
        tasks = batch * pos_blocks
        blocks = min(_CORES, tasks)
        steps = (tasks + blocks - 1) // blocks
        scale_len = batch * heads_kv
        dvec = dim // _GROUP

        @T.prim_func
        def main(
            X: T.Tensor((rows * dim,), "uint8"),
            Scale: T.Tensor((batch * heads_kv,), "float32"),
            Y: T.Tensor((rows * dim,), dt),
        ):
            with T.Kernel(blocks) as bx:
                factor = T.alloc_shared((batch * heads_kv,), "float32")
                raw = T.alloc_shared((R * dim,), "uint8")
                codes = T.view(raw, (R * dim,), dtype="float8_e4m3fn")
                yb = T.alloc_shared((R * dim,), dt)
                T.copy(Scale, factor)
                for step in T.serial(steps):
                    task = step * blocks + bx
                    if task < tasks:
                        b = task // pos_blocks
                        blk = task % pos_blocks
                        base = (b * seqlen + blk * P) * heads * dim
                        T.copy(X[base : base + R * dim], raw)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            for pp in T.serial(P):
                                for hh in tuple(range(heads)):
                                    off = (pp * heads + hh) * dim
                                    sv = T.simd.vld(
                                        factor[b * heads_kv + hh // groups], dist="BRC_B32"
                                    )
                                    for col in tuple(range(dvec)):
                                        payload = T.simd.vld(
                                            codes[off + col * _GROUP], dist="UNPK4_B8"
                                        )
                                        value = T.simd.vmul(
                                            T.simd.vcvt(payload, "float32"), sv, mask
                                        )
                                        T.simd.vsts(
                                            yb[off + col * _GROUP],
                                            T.simd.vcvt(
                                                value, dt, round="ROUND_R", sat=False, part=0
                                            ),
                                            mask,
                                            dist="PK_B32",
                                        )
                        T.copy(yb, Y[base : base + R * dim])

        return tilelang.compile(main, target="ascend", out_idx=[2])

    # ---- fallback: one row per task ---------------------------------------
    tasks = rows
    blocks = min(_CORES, tasks)
    steps = (tasks + blocks - 1) // blocks

    @T.prim_func
    def main_1row(
        X: T.Tensor((rows * dim,), "uint8"),
        Scale: T.Tensor((batch * heads_kv,), "float32"),
        Y: T.Tensor((rows * dim,), dt),
    ):
        with T.Kernel(blocks) as bx:
            raw = T.alloc_shared((dim,), "uint8")
            codes = T.view(raw, (dim,), dtype="float8_e4m3fn")
            factor = T.alloc_shared((8,), "float32")
            yb = T.alloc_shared((dim,), dt)
            for step in T.serial(steps):
                task = step * blocks + bx
                if task < tasks:
                    b = task // (seqlen * heads)
                    h = task % heads
                    kv = h // groups
                    T.copy(Scale[b * heads_kv + kv : b * heads_kv + kv + 1], factor[:1])
                    T.copy(X[task * dim : (task + 1) * dim], raw)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for col in T.serial(dim // _GROUP):
                            payload = T.simd.vld(codes[col * _GROUP], dist="UNPK4_B8")
                            value = T.simd.vmul(
                                T.simd.vcvt(payload, "float32"),
                                T.simd.vld(factor[0], dist="BRC_B32"),
                                mask,
                            )
                            T.simd.vsts(
                                yb[col * _GROUP],
                                T.simd.vcvt(value, dt, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                    T.copy(yb, Y[task * dim : (task + 1) * dim])

    return tilelang.compile(main_1row, target="ascend", out_idx=[2])


def dequant_fp8_rows(x, scale, *, batch, seqlen, heads, heads_kv, out_dtype):
    """Dequantize one BSHD FP8 tensor with its ``[B, H_kv]`` FP32 scales.

    Args:
        x: ``float8_e4m3fn`` tensor, ``[B, S, H, D]``, contiguous.
        scale: ``float32`` tensor, ``[B, H_kv]``, contiguous.
        batch, seqlen, heads, heads_kv, out_dtype: the call's shape and the type the
            dequantized tensor takes.

    Returns:
        A contiguous ``out_dtype`` tensor shaped like ``x``.
    """
    dim = x.shape[-1]
    reason = dequant_unavailable(batch, seqlen, heads, heads_kv, dim, out_dtype)
    if reason is not None:
        raise ValueError(reason)
    if tuple(x.shape) != (batch, seqlen, heads, dim):
        raise ValueError(f"x must be [{batch}, {seqlen}, {heads}, {dim}], got {tuple(x.shape)}")
    if tuple(scale.shape) != (batch, heads_kv):
        raise ValueError(f"scale must be [{batch}, {heads_kv}], got {tuple(scale.shape)}")
    kernel = _build(batch, seqlen, heads, heads_kv, dim, out_dtype)
    flat = kernel(x.reshape(-1).view(torch.uint8), scale.reshape(-1))
    return flat.view(x.shape)

"""OpenTileIR/Triton MLA latent cache write v2 (MLAKVCacheWriteFwdOp).

Writes the row ``kv_c[n] || k_pe[n]`` (optionally rotated per ``positions[n]``
from ``cos_sin_cache``) into ``kv_cache`` row ``slot_mapping[n]``, in place.
A ``-1`` slot skips the token and no other cache row is touched.  An FP8 E4M3
cache stores ``clamp(x / scale, -448, 448)`` with torch's round-to-nearest-even
cast and NaN propagation; a rope result is rounded once to the input dtype
before the division, exactly like the reference.

Layout (all official cases): rows are contiguous and every inner dimension is
32 B aligned (DC=512, PE=64, cache row DC+PE=576).

v2 follows the structural recipe of the PagedKVCacheWriteFwdOp OpenTileIR
candidate:
  * R tokens per program (R picked by N), split into two R/2 half-tiles for
    R >= 8; each half's ``kv_c`` (and, without rope, ``k_pe``) is read with a
    single 2-D DMA of a contiguous ``[H, W]`` tile (W is a constexpr).
  * FP8 conversion uses the comparison ``where`` chain (saturates finite
    overflow and infinities to +-448, preserves NaN) before the backend E4M3
    cast.
  * Rows are extracted with Ascend's ``extract_slice`` (a free view) and
    stored to their slot rows with 1-D DMA inside per-row ``slot >= 0``
    branches: one 512-wide store and one 64-wide store per row, matching the
    two non-contiguous source tensors (the 576-wide cache row cannot be a
    single power-of-two tile).
  * Rope: neox pairs are the contiguous halves of ``k_pe`` (row loop; the
    only official neox case is the 7-token one).  Interleaved pairs are the
    even/odd members and use three small kernels, because on this backend
    join/reshape do not lower, 2-D stride-2 FP8 stores are rejected and
    stride-2 loads are the MTE2 bottleneck (about 60 us on the 4096-token
    fp8-rope case):
      1. ``_deinterleave16`` reads k_pe as uint32 words, splits each
         (even, odd) pair of 16-bit values and writes two contiguous
         ``[N, PE/2]`` buffers through uint16 views;
      2. ``_mla_kv_write_fast`` rotates the two contiguous half tiles against
         one 2-D cos/sin gather over the H positions rows, stores the two
         rotated halves row-major to a small scratch buffer and writes kv_c;
      3. ``_mla_interleave_rope`` reads the scratch as uint8 (FP8 cache) or
         uint16 (16-bit cache) words, packs each (even, odd) pair into one
         16-bit/32-bit word and writes the interleaved 64-wide row through a
         dtype view of the cache.
  * ``multibuffer=False`` at launch (many buffer groups otherwise make the
    backend insert PIPE_ALL barriers).
  * Generic fallback: one token per program with masked 1-D tiles for any
    DC/PE or slot pattern, kept from the verified v0 pilot.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.ascend.extension import extract_slice

_POW2_DIM = (32, 64, 128, 256, 512, 1024, 2048, 4096)


@triton.jit
def _quant_fp8(x, scale):
    # Exact IEEE fp32 division by the scale, then torch-semantics clamp to
    # +-448 with comparisons: +-inf and finite overflow become +-448, NaN
    # fails both comparisons and is returned unchanged (the backend E4M3 cast
    # would otherwise turn overflow/inf into NaN).  This select formulation is
    # the one used by the PagedKVCacheWriteFwdOp OpenTileIR candidate and is
    # measurably faster than clamp/min/max + NaN restore on this backend.
    y = x.to(tl.float32) / scale
    y = tl.where(y > 448.0, 448.0, y)
    y = tl.where(y < -448.0, -448.0, y)
    return y.to(tl.float8e4nv)


@triton.jit
def _emit_plain(kc, kp, cache_ptr, slots_ptr, row0, cols_c, cols_p,
                DC: tl.constexpr, PE: tl.constexpr, H: tl.constexpr):
    # kc: [H, DC], kp: [H, PE], already quantized when the cache is FP8.
    for i in tl.static_range(H):
        slot = tl.load(slots_ptr + row0 + i).to(tl.int64)
        if slot >= 0:
            d = slot * (DC + PE)
            rc = extract_slice(kc, [i, 0], [1, DC], [1, 1])
            rp = extract_slice(kp, [i, 0], [1, PE], [1, 1])
            tl.store(cache_ptr + d + cols_c[None, :], rc)
            tl.store(cache_ptr + d + DC + cols_p[None, :], rp)


@triton.jit
def _emit_rope(kc, k_pe_ptr, k_pe_odd_ptr, cache_ptr, scratch_ptr,
               slots_ptr, scale, pos_ptr, cs_ptr, row0, cols_c, cols_p,
               cols_h,
               DC: tl.constexpr, PE: tl.constexpr, H: tl.constexpr,
               NEOX: tl.constexpr, QUANT: tl.constexpr, DTYPE: tl.constexpr):
    # kc: [H, DC] already quantized when the cache is FP8.
    if NEOX:
        # neox pairs are the two contiguous halves of k_pe.  The official neox
        # case is the tiny odd-token one (R == 1), so the row loop is fine.
        for i in tl.static_range(H):
            row = row0 + i
            slot = tl.load(slots_ptr + row).to(tl.int64)
            if slot >= 0:
                pos = tl.load(pos_ptr + row).to(tl.int64)
                tab = pos * PE
                cos = tl.load(cs_ptr + tab + cols_h).to(tl.float32)
                sin = tl.load(cs_ptr + tab + (PE // 2) + cols_h).to(
                    tl.float32)
                base = row.to(tl.int64) * PE
                a = tl.load(k_pe_ptr + base + cols_h).to(tl.float32)
                b = tl.load(k_pe_ptr + base + (PE // 2) + cols_h).to(
                    tl.float32)
                o1 = (a * cos - b * sin).to(DTYPE)
                o2 = (b * cos + a * sin).to(DTYPE)
                if QUANT:
                    o1 = _quant_fp8(o1, scale)
                    o2 = _quant_fp8(o2, scale)
                d = slot * (DC + PE)
                rc = extract_slice(kc, [i, 0], [1, DC], [1, 1])
                tl.store(cache_ptr + d + cols_c[None, :], rc)
                tl.store(cache_ptr + d + DC + cols_h, o1)
                tl.store(cache_ptr + d + DC + (PE // 2) + cols_h, o2)
    else:
        # interleaved pairs over all H rows together, entirely in 2-D tiles:
        # the even and odd members are the two contiguous [N, PE/2] buffers
        # built by _deinterleave16 (a 2-D load each), cos/sin are one 2-D
        # gather of the H table rows,
        # and the rotation stays in 2-D.  The two rotated halves are written
        # contiguously to the scratch row (even half, then odd half); the
        # second kernel interleaves them through a byte/halfword view of the
        # cache.
        HALF: tl.constexpr = PE // 2
        rows = row0 + tl.arange(0, H)
        rbase = rows[:, None].to(tl.int64) * HALF
        # The wrapper de-interleaves k_pe with one tiny contiguous kernel into
        # two [N, HALF] rows (even members, odd members); both are read here
        # as contiguous 2-D tiles.
        a2 = tl.load(k_pe_ptr + rbase + cols_h[None, :]).to(tl.float32)
        b2 = tl.load(k_pe_odd_ptr + rbase + cols_h[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + rows).to(tl.int64)
        tab = pos[:, None] * PE + cols_h[None, :]
        cos = tl.load(cs_ptr + tab).to(tl.float32)
        sin = tl.load(cs_ptr + tab + HALF).to(tl.float32)
        o1 = (a2 * cos - b2 * sin).to(DTYPE)
        o2 = (b2 * cos + a2 * sin).to(DTYPE)
        if QUANT:
            o1 = _quant_fp8(o1, scale)
            o2 = _quant_fp8(o2, scale)
        for i in tl.static_range(H):
            row = row0 + i
            srow = row.to(tl.int64) * PE
            r1 = extract_slice(o1, [i, 0], [1, HALF], [1, 1])
            r2 = extract_slice(o2, [i, 0], [1, HALF], [1, 1])
            tl.store(scratch_ptr + srow + cols_h[None, :], r1)
            tl.store(scratch_ptr + srow + HALF + cols_h[None, :], r2)
            slot = tl.load(slots_ptr + row).to(tl.int64)
            if slot >= 0:
                d = slot * (DC + PE)
                rc = extract_slice(kc, [i, 0], [1, DC], [1, 1])
                tl.store(cache_ptr + d + cols_c[None, :], rc)


@triton.jit
def _deinterleave16(src_u32_ptr, even_u16_ptr, odd_u16_ptr,
                    HALF: tl.constexpr, R: tl.constexpr, H: tl.constexpr,
                    SPLIT: tl.constexpr):
    # k_pe viewed as uint32 holds one (even, odd) pair of 16-bit values per
    # word; write the two members to two [N, HALF] buffers through uint16
    # views of input-dtype tensors.  This replaces byte-stride-2 k_pe reads in
    # the rotation kernel (those were the MTE2 bottleneck: stride-2 gathers of
    # k_pe took ~60 us on the 4096-token fp8-rope case).
    pid = tl.program_id(0)
    row0 = pid * R
    cols = tl.arange(0, HALF)
    cols_u = cols[None, :]
    rows_a = row0 + tl.arange(0, H)
    ra = rows_a[:, None].to(tl.int64) * HALF
    p = tl.load(src_u32_ptr + ra + cols_u)
    tl.store(even_u16_ptr + ra + cols_u, (p & 0xFFFF).to(tl.uint16))
    tl.store(odd_u16_ptr + ra + cols_u, (p >> 16).to(tl.uint16))
    if SPLIT:
        rows_b = row0 + H + tl.arange(0, H)
        rb = rows_b[:, None].to(tl.int64) * HALF
        p = tl.load(src_u32_ptr + rb + cols_u)
        tl.store(even_u16_ptr + rb + cols_u, (p & 0xFFFF).to(tl.uint16))
        tl.store(odd_u16_ptr + rb + cols_u, (p >> 16).to(tl.uint16))


@triton.jit
def _mla_kv_write_fast(kv_c_ptr, k_pe_ptr, k_pe_odd_ptr, cache_ptr,
                       scratch_ptr, slots_ptr, scale_ptr, pos_ptr, cs_ptr,
                       DC: tl.constexpr, PE: tl.constexpr,
                       R: tl.constexpr, H: tl.constexpr, SPLIT: tl.constexpr,
                       FUSE_ROPE: tl.constexpr, NEOX: tl.constexpr,
                       QUANT: tl.constexpr, DTYPE: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * R
    cols_c = tl.arange(0, DC)
    cols_p = tl.arange(0, PE)
    cols_h = tl.arange(0, PE // 2)
    scale = 1.0
    if QUANT:
        scale = tl.load(scale_ptr)

    rows_a = row0 + tl.arange(0, H)
    kc_a = tl.load(kv_c_ptr + rows_a[:, None].to(tl.int64) * DC
                   + cols_c[None, :])
    if SPLIT:
        rows_b = row0 + H + tl.arange(0, H)
        kc_b = tl.load(kv_c_ptr + rows_b[:, None].to(tl.int64) * DC
                       + cols_c[None, :])
    if not FUSE_ROPE:
        kp_a = tl.load(k_pe_ptr + rows_a[:, None].to(tl.int64) * PE
                       + cols_p[None, :])
        if SPLIT:
            kp_b = tl.load(k_pe_ptr + rows_b[:, None].to(tl.int64) * PE
                           + cols_p[None, :])

    if QUANT:
        kc_a = _quant_fp8(kc_a, scale)
        if not FUSE_ROPE:
            kp_a = _quant_fp8(kp_a, scale)
    if FUSE_ROPE:
        _emit_rope(kc_a, k_pe_ptr, k_pe_odd_ptr, cache_ptr, scratch_ptr,
                   slots_ptr, scale, pos_ptr, cs_ptr, row0, cols_c, cols_p,
                   cols_h, DC, PE, H, NEOX, QUANT, DTYPE)
    else:
        _emit_plain(kc_a, kp_a, cache_ptr, slots_ptr, row0, cols_c, cols_p,
                    DC, PE, H)

    if SPLIT:
        if QUANT:
            kc_b = _quant_fp8(kc_b, scale)
            if not FUSE_ROPE:
                kp_b = _quant_fp8(kp_b, scale)
        if FUSE_ROPE:
            _emit_rope(kc_b, k_pe_ptr, k_pe_odd_ptr, cache_ptr,
                       scratch_ptr, slots_ptr, scale, pos_ptr, cs_ptr,
                       row0 + H, cols_c, cols_p, cols_h, DC, PE, H, NEOX,
                       QUANT, DTYPE)
        else:
            _emit_plain(kc_b, kp_b, cache_ptr, slots_ptr, row0 + H, cols_c,
                        cols_p, DC, PE, H)


@triton.jit
def _mla_interleave_rope(scratch_ptr, cache_pack_ptr, slots_ptr,
                         PE: tl.constexpr, ROWP: tl.constexpr,
                         STARTP: tl.constexpr,
                         R: tl.constexpr, H: tl.constexpr, SPLIT: tl.constexpr,
                         QUANT: tl.constexpr):
    # scratch is a uint8 view [N, PE] for an FP8 cache and a uint16 view
    # [N, PE] for a 16-bit cache; cache_pack_ptr is the matching uint16/uint32
    # view of the cache.  Row r of scratch holds o1 (even members) then o2
    # (odd members); packing each pair into one word of the cache view writes
    # the interleaved row with one contiguous 32-word store per row.
    pid = tl.program_id(0)
    row0 = pid * R
    cols_h = tl.arange(0, PE // 2)
    rows_a = row0 + tl.arange(0, H)
    lo_a = tl.load(scratch_ptr + rows_a[:, None].to(tl.int64) * PE
                   + cols_h[None, :])
    hi_a = tl.load(scratch_ptr + rows_a[:, None].to(tl.int64) * PE
                   + (PE // 2) + cols_h[None, :])
    if QUANT:
        pack_a = lo_a.to(tl.uint16) | (hi_a.to(tl.uint16) << 8)
    else:
        pack_a = lo_a.to(tl.uint32) | (hi_a.to(tl.uint32) << 16)
    for i in tl.static_range(H):
        slot = tl.load(slots_ptr + row0 + i).to(tl.int64)
        if slot >= 0:
            rp = extract_slice(pack_a, [i, 0], [1, PE // 2], [1, 1])
            tl.store(cache_pack_ptr + slot * ROWP + STARTP
                     + cols_h[None, :], rp)
    if SPLIT:
        rows_b = row0 + H + tl.arange(0, H)
        lo_b = tl.load(scratch_ptr + rows_b[:, None].to(tl.int64) * PE
                       + cols_h[None, :])
        hi_b = tl.load(scratch_ptr + rows_b[:, None].to(tl.int64) * PE
                       + (PE // 2) + cols_h[None, :])
        if QUANT:
            pack_b = lo_b.to(tl.uint16) | (hi_b.to(tl.uint16) << 8)
        else:
            pack_b = lo_b.to(tl.uint32) | (hi_b.to(tl.uint32) << 16)
        for i in tl.static_range(H):
            slot = tl.load(slots_ptr + row0 + H + i).to(tl.int64)
            if slot >= 0:
                rp = extract_slice(pack_b, [i, 0], [1, PE // 2], [1, 1])
                tl.store(cache_pack_ptr + slot * ROWP + STARTP
                         + cols_h[None, :], rp)


@triton.jit
def _mla_kv_write_generic(
    kv_c_ptr,
    k_pe_ptr,
    cache_ptr,
    slots_ptr,
    scale_ptr,
    pos_ptr,
    cs_ptr,
    DC,
    PE,
    BLOCK_DC: tl.constexpr,
    BLOCK_PE: tl.constexpr,
    HALF: tl.constexpr,
    FUSE_ROPE: tl.constexpr,
    NEOX: tl.constexpr,
    QUANT: tl.constexpr,
    DTYPE: tl.constexpr,
    MASK_DC: tl.constexpr,
    MASK_PE: tl.constexpr,
):
    # v0 pilot fallback: one program per token, masked 1-D tiles.
    pid = tl.program_id(0)
    slot = tl.load(slots_ptr + pid).to(tl.int64)
    if slot >= 0:
        row = DC + PE
        dst = slot * row
        if QUANT:
            scale = tl.load(scale_ptr)
        offs_dc = tl.arange(0, BLOCK_DC)
        src_c = pid.to(tl.int64) * DC + offs_dc
        if MASK_DC:
            m_dc = offs_dc < DC
            c = tl.load(kv_c_ptr + src_c, mask=m_dc, other=0.0)
        else:
            c = tl.load(kv_c_ptr + src_c)
        if QUANT:
            c_out = _quant_fp8(c, scale)
        else:
            c_out = c
        if MASK_DC:
            tl.store(cache_ptr + dst + offs_dc, c_out, mask=m_dc)
        else:
            tl.store(cache_ptr + dst + offs_dc, c_out)

        dst_pe = dst + DC
        if FUSE_ROPE:
            pos = tl.load(pos_ptr + pid).to(tl.int64)
            offs_h = tl.arange(0, HALF)
            if MASK_PE:
                m_h = offs_h < (PE // 2)
                tab = pos * PE + offs_h
                cos = tl.load(cs_ptr + tab, mask=m_h, other=0.0).to(tl.float32)
                sin = tl.load(cs_ptr + tab + (PE // 2), mask=m_h, other=0.0).to(
                    tl.float32)
                src_pe = pid.to(tl.int64) * PE + offs_h
                if NEOX:
                    a = tl.load(k_pe_ptr + src_pe, mask=m_h, other=0.0).to(
                        tl.float32)
                    b = tl.load(k_pe_ptr + src_pe + (PE // 2), mask=m_h,
                                other=0.0).to(tl.float32)
                    o1 = (a * cos - b * sin).to(DTYPE)
                    o2 = (b * cos + a * sin).to(DTYPE)
                    if QUANT:
                        o1 = _quant_fp8(o1, scale)
                        o2 = _quant_fp8(o2, scale)
                    tl.store(cache_ptr + dst_pe + offs_h, o1, mask=m_h)
                    tl.store(cache_ptr + dst_pe + (PE // 2) + offs_h, o2,
                             mask=m_h)
                else:
                    offs_h2 = 2 * tl.arange(0, HALF)
                    m_h2 = offs_h2 < PE
                    src2 = pid.to(tl.int64) * PE + offs_h2
                    a = tl.load(k_pe_ptr + src2, mask=m_h2, other=0.0).to(
                        tl.float32)
                    b = tl.load(k_pe_ptr + src2 + 1, mask=m_h2, other=0.0).to(
                        tl.float32)
                    o1 = (a * cos - b * sin).to(DTYPE)
                    o2 = (b * cos + a * sin).to(DTYPE)
                    if QUANT:
                        o1 = _quant_fp8(o1, scale)
                        o2 = _quant_fp8(o2, scale)
                    tl.store(cache_ptr + dst_pe + offs_h2, o1, mask=m_h2)
                    tl.store(cache_ptr + dst_pe + offs_h2 + 1, o2, mask=m_h2)
            else:
                tab = pos * PE + offs_h
                cos = tl.load(cs_ptr + tab).to(tl.float32)
                sin = tl.load(cs_ptr + tab + (PE // 2)).to(tl.float32)
                src_pe = pid.to(tl.int64) * PE + offs_h
                if NEOX:
                    a = tl.load(k_pe_ptr + src_pe).to(tl.float32)
                    b = tl.load(k_pe_ptr + src_pe + (PE // 2)).to(tl.float32)
                    o1 = (a * cos - b * sin).to(DTYPE)
                    o2 = (b * cos + a * sin).to(DTYPE)
                    if QUANT:
                        o1 = _quant_fp8(o1, scale)
                        o2 = _quant_fp8(o2, scale)
                    tl.store(cache_ptr + dst_pe + offs_h, o1)
                    tl.store(cache_ptr + dst_pe + (PE // 2) + offs_h, o2)
                else:
                    offs_h2 = 2 * tl.arange(0, HALF)
                    src2 = pid.to(tl.int64) * PE + offs_h2
                    a = tl.load(k_pe_ptr + src2).to(tl.float32)
                    b = tl.load(k_pe_ptr + src2 + 1).to(tl.float32)
                    o1 = (a * cos - b * sin).to(DTYPE)
                    o2 = (b * cos + a * sin).to(DTYPE)
                    if QUANT:
                        o1 = _quant_fp8(o1, scale)
                        o2 = _quant_fp8(o2, scale)
                    tl.store(cache_ptr + dst_pe + offs_h2, o1)
                    tl.store(cache_ptr + dst_pe + offs_h2 + 1, o2)
        else:
            offs_pe = tl.arange(0, BLOCK_PE)
            src_pe = pid.to(tl.int64) * PE + offs_pe
            if MASK_PE:
                m_pe = offs_pe < PE
                kp = tl.load(k_pe_ptr + src_pe, mask=m_pe, other=0.0)
                if QUANT:
                    kp = _quant_fp8(kp, scale)
                tl.store(cache_ptr + dst_pe + offs_pe, kp, mask=m_pe)
            else:
                kp = tl.load(k_pe_ptr + src_pe)
                if QUANT:
                    kp = _quant_fp8(kp, scale)
                tl.store(cache_ptr + dst_pe + offs_pe, kp)


_R_16BIT = int(os.environ.get("OTMLAKV2_R", "0"))       # 0 = auto
_R_FP8 = int(os.environ.get("OTMLAKV2_R_FP8", "0"))     # 0 = auto
_R_ROPE = int(os.environ.get("OTMLAKV2_R_ROPE", "0"))   # 0 = auto


def _pick_r(n, dc, pe, quant, rope):
    env_r = _R_ROPE if rope else (_R_FP8 if quant else _R_16BIT)
    if env_r:
        r = env_r
    elif rope:
        # Rope is bound by the per-row cos/sin gather and the scratch pass:
        # R=16 at prefill scale, R=4 for small token counts (kimi N=128).
        r = 16 if n >= 1024 else (4 if n >= 16 else 1)
    elif quant:
        r = 16 if n >= 1024 else (8 if n >= 128 else (4 if n >= 16 else 1))
    else:
        # 16-bit no-rope is pure bandwidth: R=32 (two 16-row half tiles) was
        # the best of R=8/16/32/64 on the 16384-token prefill cases.
        r = 32 if n >= 1024 else (8 if n >= 128 else (4 if n >= 16 else 1))
    # UB guard in the spirit of the PagedKVCacheWrite candidate; the row is
    # dc + pe elements and the two halves are live one after the other.
    while r > 1 and (n % r or r * (dc + pe) * (6 if quant else 4) > 150000
                     or r not in (1, 2, 4, 8, 16, 32, 64)):
        r //= 2
    return r


def mla_kv_cache_write(
    kv_c,
    k_pe,
    kv_cache,
    slot_mapping,
    scale=None,
    positions=None,
    cos_sin_cache=None,
    *,
    fuse_rope=False,
    rope_layout="neox",
):
    """Scatter one MLA cache row per token; returns the mutated ``kv_cache``."""
    kv_c = kv_c.contiguous()
    k_pe = k_pe.contiguous()
    slot_mapping = slot_mapping.contiguous()
    n = kv_c.shape[0]
    if n == 0:
        return kv_cache
    dc = kv_c.shape[1]
    pe = k_pe.shape[1]
    if fuse_rope:
        if positions is None or cos_sin_cache is None:
            raise ValueError("fuse_rope requires positions and cos_sin_cache")
        if pe % 2:
            raise ValueError("fuse_rope requires an even rope_dim")
        positions = positions.contiguous()
        cos_sin_cache = cos_sin_cache.contiguous()
    quant = kv_cache.dtype == torch.float8_e4m3fn
    if quant and scale is None:
        raise ValueError("an fp8 cache requires scale")
    if scale is not None:
        scale = scale.contiguous()
    if kv_c.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"unsupported input dtype {kv_c.dtype}")
    dt = tl.bfloat16 if kv_c.dtype == torch.bfloat16 else tl.float16

    fast = (dc in _POW2_DIM and pe in _POW2_DIM
            and dc == triton.next_power_of_2(dc)
            and pe == triton.next_power_of_2(pe)
            and pe % 2 == 0)
    if fast and (not fuse_rope or pe >= 2):
        r = _pick_r(n, dc, pe, quant, bool(fuse_rope))
        split = r >= 8
        h = r // 2 if split else r
        interleaved = bool(fuse_rope) and rope_layout != "neox"
        if interleaved:
            scratch = torch.empty(
                (n, pe),
                dtype=torch.float8_e4m3fn if quant else kv_c.dtype,
                device=kv_cache.device,
            )
            scratch_arg = scratch
            k_pe_even = torch.empty((n, pe // 2), dtype=kv_c.dtype,
                                    device=kv_cache.device)
            k_pe_odd = torch.empty((n, pe // 2), dtype=kv_c.dtype,
                                   device=kv_cache.device)
            _deinterleave16[(n // r,)](
                k_pe.view(torch.uint32),
                k_pe_even.view(torch.uint16),
                k_pe_odd.view(torch.uint16),
                HALF=pe // 2,
                R=r,
                H=h,
                SPLIT=split,
            )
            k_pe_arg = k_pe_even
            k_pe_odd_arg = k_pe_odd
        else:
            scratch = None
            scratch_arg = kv_cache
            k_pe_arg = k_pe
            k_pe_odd_arg = k_pe
        _mla_kv_write_fast[(n // r,)](
            kv_c,
            k_pe_arg,
            k_pe_odd_arg,
            kv_cache,
            scratch_arg,
            slot_mapping,
            scale if scale is not None else kv_c,
            positions if positions is not None else slot_mapping,
            cos_sin_cache if cos_sin_cache is not None else kv_c,
            DC=dc,
            PE=pe,
            R=r,
            H=h,
            SPLIT=split,
            FUSE_ROPE=bool(fuse_rope),
            NEOX=(rope_layout == "neox"),
            QUANT=quant,
            DTYPE=dt,
            multibuffer=False,
        )
        if interleaved:
            if quant:
                scratch_view = scratch.view(torch.uint8)
                pack = kv_cache.view(torch.uint16)
            else:
                scratch_view = scratch.view(torch.uint16)
                pack = kv_cache.view(torch.uint32)
            _mla_interleave_rope[(n // r,)](
                scratch_view,
                pack,
                slot_mapping,
                PE=pe,
                ROWP=(dc + pe) // 2,
                STARTP=dc // 2,
                R=r,
                H=h,
                SPLIT=split,
                QUANT=quant,
            )
        return kv_cache

    block_dc = triton.next_power_of_2(dc)
    block_pe = triton.next_power_of_2(pe)
    half = triton.next_power_of_2(max(1, pe // 2))
    _mla_kv_write_generic[(n,)](
        kv_c,
        k_pe,
        kv_cache,
        slot_mapping,
        scale if scale is not None else kv_c,
        positions if positions is not None else slot_mapping,
        cos_sin_cache if cos_sin_cache is not None else kv_c,
        dc,
        pe,
        BLOCK_DC=block_dc,
        BLOCK_PE=block_pe,
        HALF=half,
        FUSE_ROPE=bool(fuse_rope),
        NEOX=(rope_layout == "neox"),
        QUANT=quant,
        DTYPE=dt,
        MASK_DC=(block_dc != dc),
        MASK_PE=(block_pe != pe),
    )
    return kv_cache

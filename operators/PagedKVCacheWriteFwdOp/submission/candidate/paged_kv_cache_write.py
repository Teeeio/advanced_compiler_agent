"""OpenTileIR/Triton paged KV cache write.

Scatters token rows ``k`` / ``v`` into the page-pool rows ``slot_mapping`` names,
in place. A ``-1`` slot skips the token; every other row of the pools is left
untouched. An FP8 E4M3 cache stores ``clamp(x / scale, -448, 448)`` with torch's
round-to-nearest-even cast (NaN preserved, finite overflow and infinities
saturated to +/-448).

Implementation (chosen in ``run_cfg``):

* Fast path (row width W a power of two, token count divisible by R): one
  program handles R consecutive tokens, split into two half-tiles of R/2 rows
  (``_kv_write_split``). Each half's pool loads a contiguous ``[R/2, W]`` tile
  with a single 2-D DMA descriptor (``W`` is a compile-time constant so the
  compiler proves contiguity); for an FP8 cache the half-tile is converted in
  the vector pipe (exact IEEE fp32 division by the scale, scalar min/max
  saturation, explicit NaN restore, then the backend E4M3 cast) and its rows
  are extracted with Ascend's ``extract_slice`` (a free view) and stored to
  their slot rows with 1-D DMA inside per-row ``slot >= 0`` branches while the
  next half converts. The per-row branch is uniform on the benchmark inputs and
  is measurably faster than a separable uniform branch (the latter needs a
  vector slot load plus a ``tl.min`` reduction and duplicates the store path).
  R == 1 uses the single-tile ``_kv_write_tile``.  ``multibuffer=False`` at
  launch: on this backend the multibuffer pass inserts full-pipe barriers
  between per-row copies when there are many buffer groups.
* Generic path: one token per program with a masked 1-D tile, supporting any
  W and N (including non-power-of-two W and negative slots).
"""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra.ascend.extension import extract_slice

_POW2_W = (64, 128, 256, 512, 1024, 2048, 4096)


@triton.jit
def _conv(x, scale):
    # Exact IEEE fp32 division by the scale, then torch-semantics clamp to
    # +-448 using comparisons: +-inf and finite overflow become +-448, while
    # NaN fails both comparisons and is returned unchanged (the backend E4M3
    # cast would otherwise turn overflow/inf into NaN, and scalar min/max
    # return the non-NaN operand for NaN).  This select formulation is also
    # measurably faster than min/max + explicit NaN restore on this backend.
    y = x.to(tl.float32) / scale
    y = tl.where(y > 448.0, 448.0, y)
    y = tl.where(y < -448.0, -448.0, y)
    return y.to(tl.float8e4nv)


@triton.jit
def _kv_write_tile(k_ptr, v_ptr, kp_ptr, vp_ptr, slots_ptr, ks_ptr, vs_ptr,
                   N, W: tl.constexpr, R: tl.constexpr, QUANT: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * R
    rows = row0 + tl.arange(0, R)
    cols = tl.arange(0, W)
    src = rows[:, None].to(tl.int64) * W + cols[None, :]
    k = tl.load(k_ptr + src)
    v = tl.load(v_ptr + src)
    if QUANT:
        ks = tl.load(ks_ptr)
        vs = tl.load(vs_ptr)
        k = _conv(k, ks)
        v = _conv(v, vs)
    for i in tl.static_range(R):
        slot = tl.load(slots_ptr + row0 + i)
        if slot >= 0:
            kr = extract_slice(k, [i, 0], [1, W], [1, 1])
            vr = extract_slice(v, [i, 0], [1, W], [1, 1])
            d = slot.to(tl.int64) * W + cols[None, :]
            tl.store(kp_ptr + d, kr)
            tl.store(vp_ptr + d, vr)


@triton.jit
def _store_rows(k, v, kp_ptr, vp_ptr, slots_ptr, row0, cols, W: tl.constexpr, H: tl.constexpr):
    for i in tl.static_range(H):
        slot = tl.load(slots_ptr + row0 + i)
        if slot >= 0:
            kr = extract_slice(k, [i, 0], [1, W], [1, 1])
            vr = extract_slice(v, [i, 0], [1, W], [1, 1])
            d = slot.to(tl.int64) * W + cols[None, :]
            tl.store(kp_ptr + d, kr)
            tl.store(vp_ptr + d, vr)


@triton.jit
def _kv_write_split(k_ptr, v_ptr, kp_ptr, vp_ptr, slots_ptr, ks_ptr, vs_ptr,
                    N, W: tl.constexpr, R: tl.constexpr, QUANT: tl.constexpr):
    # Two half-tiles per program: converting one half while the other half's
    # rows are stored overlaps the vector pipe with MTE3 (and lets the
    # scheduler pipeline the two halves' DMA/convert phases).
    pid = tl.program_id(0)
    H: tl.constexpr = R // 2
    row0 = pid * R
    cols = tl.arange(0, W)
    rows_a = row0 + tl.arange(0, H)
    rows_b = row0 + H + tl.arange(0, H)
    ka = tl.load(k_ptr + rows_a[:, None].to(tl.int64) * W + cols[None, :])
    va = tl.load(v_ptr + rows_a[:, None].to(tl.int64) * W + cols[None, :])
    kb = tl.load(k_ptr + rows_b[:, None].to(tl.int64) * W + cols[None, :])
    vb = tl.load(v_ptr + rows_b[:, None].to(tl.int64) * W + cols[None, :])
    if QUANT:
        ks = tl.load(ks_ptr)
        vs = tl.load(vs_ptr)
        ka = _conv(ka, ks)
        va = _conv(va, vs)
    _store_rows(ka, va, kp_ptr, vp_ptr, slots_ptr, row0, cols, W, H)
    if QUANT:
        kb = _conv(kb, ks)
        vb = _conv(vb, vs)
    _store_rows(kb, vb, kp_ptr, vp_ptr, slots_ptr, row0 + H, cols, W, H)


@triton.jit
def _kv_write_generic(k_ptr, v_ptr, kp_ptr, vp_ptr, slots_ptr, ks_ptr, vs_ptr,
                      W, BLOCK_W: tl.constexpr, QUANT: tl.constexpr, MASK_W: tl.constexpr):
    pid = tl.program_id(0)
    slot = tl.load(slots_ptr + pid).to(tl.int64)
    if slot >= 0:
        offs = tl.arange(0, BLOCK_W)
        src = pid.to(tl.int64) * W + offs
        dst = slot * W + offs
        if MASK_W:
            m = offs < W
            k = tl.load(k_ptr + src, mask=m, other=0.0)
            v = tl.load(v_ptr + src, mask=m, other=0.0)
        else:
            k = tl.load(k_ptr + src)
            v = tl.load(v_ptr + src)
        if QUANT:
            ks = tl.load(ks_ptr)
            vs = tl.load(vs_ptr)
            k = _conv(k, ks)
            v = _conv(v, vs)
        if MASK_W:
            tl.store(kp_ptr + dst, k, mask=m)
            tl.store(vp_ptr + dst, v, mask=m)
        else:
            tl.store(kp_ptr + dst, k)
            tl.store(vp_ptr + dst, v)


_R_16BIT = int(os.environ.get("PKV_R", "0"))       # 0 = auto
_R_FP8 = int(os.environ.get("PKV_R_FP8", "0"))     # 0 = auto


def _pick_r(n, w, quant):
    env_r = _R_FP8 if quant else _R_16BIT
    if env_r:
        r = env_r
    elif quant:
        if n >= 2048:
            r = 16
        elif n >= 512:
            r = 8
        elif n >= 64:
            r = 4
        else:
            r = 1
    else:
        # Tuned per token-count regime on Ascend950PR:
        #   N<=64  -> R=4 (16 blocks; decode 2.3 us)
        #   N=256  -> R=8 (32 blocks; gpt-oss 2.65 us)
        #   N>=1024 -> R=16 (prefill bandwidth ceiling)
        if n >= 1024:
            r = 16
        elif n >= 128:
            r = 8
        elif n >= 16:
            r = 4
        else:
            r = 1
    bytes_per_elem = 6 if quant else 4  # in+out traffic per element (approx)
    while r > 1 and (n % r or r * w * bytes_per_elem > 150000 or r not in (1, 2, 4, 8, 16)):
        r //= 2
    return r


def run_cfg(k, v, k_pages, v_pages, slot_mapping, k_scale, v_scale,
            r=None, multibuffer=False):
    """Launch with an explicit row-tile size (for tuning)."""
    n = k.shape[0]
    if n == 0:
        return k_pages, v_pages
    w = k.numel() // n
    quant = k_pages.dtype == torch.float8_e4m3fn
    ks = k_scale if k_scale is not None else k
    vs = v_scale if v_scale is not None else v
    if w in _POW2_W:
        rt = r if r is not None else _pick_r(n, w, quant)
        while rt > 1 and (n % rt or rt * w * (6 if quant else 4) > 150000 or rt not in (1, 2, 4, 8, 16)):
            rt //= 2
        if rt in (8, 16):
            _kv_write_split[(n // rt,)](
                k, v, k_pages, v_pages, slot_mapping, ks, vs, n, w, rt,
                QUANT=quant, multibuffer=multibuffer)
            return k_pages, v_pages
        if rt in (1, 2, 4):
            _kv_write_tile[(n // rt,)](
                k, v, k_pages, v_pages, slot_mapping, ks, vs, n, w, rt,
                QUANT=quant, multibuffer=multibuffer)
            return k_pages, v_pages
    block_w = max(1, triton.next_power_of_2(w))
    _kv_write_generic[(n,)](
        k, v, k_pages, v_pages, slot_mapping, ks, vs,
        w, BLOCK_W=block_w, QUANT=quant, MASK_W=block_w != w)
    return k_pages, v_pages


def paged_kv_cache_write(k, v, k_pages, v_pages, slot_mapping, k_scale=None, v_scale=None):
    k = k.contiguous()
    v = v.contiguous()
    slot_mapping = slot_mapping.contiguous()
    k_scale = None if k_scale is None else k_scale.contiguous()
    v_scale = None if v_scale is None else v_scale.contiguous()
    return run_cfg(k, v, k_pages, v_pages, slot_mapping, k_scale, v_scale)

"""Scatter new K/V rows into the page pool their slots name, on Ascend 950.

The write reads the tokens as tiles of contiguous rows. A block owns a tile (or
two/four tiles) of tokens and a column segment of their rows, stages each tile
into the Unified Buffer with one descriptor per pool, optionally encodes FP8 in
the vector registers, and scatters its rows into the slots the mapping names
with a DMA copy per row segment. A token whose slot is ``-1`` is skipped; every
other token writes the same columns of its key and value rows, so the slot load
is paid once for the two stores. An FP8 cache divides by the scale and uses
Torch's clamp semantics (NaN preserved, finite overflow and infinities
saturated to +-448) before the E4M3 cast.

Scheduling: the quantised path states its pipe dependencies explicitly
(``tl.enable_auto_schedule=False``) because distinct non-negative slots are
the caller's obligation, so two row stores never target the same row. It
overlaps the K/V row loads, queues both conversions on the vector pipe, and
scatters rows while the other tile converts. Two-tile blocks cover the common
geometries; when two-tile blocks would leave a second wave of the 56 vector
cores mostly idle, four-tile blocks reuse the same two UB buffers and fold the
two waves into one continuous pipeline (row loads of the next tile are
decoupled from the scatter drain of the previous owner). A merged K/V
two-tile variant packs both pools into one contiguous UB tile for the 512-column
small case, which enables 1024-lane vectorized conversion with 10-row tiles and
52 single-wave blocks. The 16-bit build routes its row stores through the hinted
DMA path (``WBH_FV``), reads with ``NOTALLOC_KEEP`` so the written pool keeps
the cache, and holds at the HBM read-bandwidth floor. Token and slot bounds are guarded by the kernel itself, so
the compiler's redundant safe-memory checks are turned off with ``T.assume``.
"""

import functools
from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    PagedKVCacheWriteCall,
    PagedKVCacheWriteFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendPagedKVCacheWriteKernel"]

_FP8_E4M3FN = "float8_e4m3fn"
# perf5: L2 write policy of the UB->GM store copies (store path only; every
# GM->UB load keeps the backend default).  ``asc_store_l2_cache_mode`` ints:
# 0 normal_first_victim, 4 notalloc_clean (the backend's store default,
# ``op/copy.cc kStoreDefaultL2CacheCtrl``), 8 write-back-hit first-victim.
# The name must be the *string*: an int expression such as ``8 or None`` is
# traced into TIR ``Or`` and silently degrades to 1 (team experience).
_WRITE_L2 = 'WBH_FV'
_FP8_MAX = 448.0
_VECTOR_CORES = 56  # Ascend950PR_9579 vector cores (statectl platform)
_FP8_MAX_ROWS = 64  # UB: rows x cols x (2+1) B x 2 pools <= 196 KB
_FP8_THREADS = 2048  # backend lane cap (TRAP-950-simt-thread-cap)
_IN_DTYPES = ("float16", "bfloat16")
_FORCE_DMA16 = True  # perf5 c3: route the 16-bit row store through T.copy
_THREADS = 128
_DEFAULT_BLOCK_ROWS = 16
_DEFAULT_BLOCK_COLS = 128

def _conversion_threads(rows, cols, quantized):
    """Lane count for the quantised conversion pass.

    The pass is issue bound, not bandwidth bound: without the clamp it was 3.46 us
    per block with 1024 lanes and 1.55 us with 2048 (4096x512 fp8 case), so it
    takes the widest lane domain the backend allows (2048) -- but never more than
    half the tile, so every lane still converts at least two elements.  With the
    exact clamp restored the two lane counts tie (14.75 vs 14.86 us interleaved),
    so 2048 is kept because it is never worse.
    """
    base = 1024 if (quantized and rows * cols >= 16384) else (
        512 if rows * cols >= 8192 else _THREADS)
    if not quantized:
        return base
    if rows == 10:
        total = rows * cols * 2
        want = min(_FP8_THREADS, max(32, total // 2))
        threads = 32
        while threads * 2 <= want:
            threads *= 2
        while threads > 32 and (total % threads != 0 or (total // threads) % 2 != 0):
            threads //= 2
        return threads
    total = rows * cols
    want = min(_FP8_THREADS, max(32, total // 2))
    threads = 32
    while threads * 2 <= want:
        threads *= 2
    while threads > 32 and (total % threads != 0 or (total // threads) % 2 != 0):
        threads //= 2
    return threads


@functools.lru_cache(maxsize=256)
def _build(heads_kv, dim, physical_tokens, in_dtype, cache_dtype, cols, rows, tiles_per_block=2):
    """Compile one specialised program; cached per geometry and tile shape."""
    row_width = heads_kv * dim
    quantized = cache_dtype == _FP8_E4M3FN
    cols = cols if (row_width % cols == 0 and cols <= row_width) else row_width
    nchunks = row_width // cols
    tokens = T.dynamic("tokens")
    slot_dtype = "int32" if physical_tokens < 2**31 else "int64"
    # fp8 stores are one byte wide: the vector path cannot widen them, so the
    # quantised build keeps the DMA store (a 512 B row segment) while a 16-bit
    # tile big enough to fill the lanes stores straight to GM with no MTE3 drain
    # per row (measured: the lane path wins from a 4096-element tile up).
    store_dma = quantized or _FORCE_DMA16 or rows * cols < 4096
    threads = _conversion_threads(rows, cols, quantized)
    item = 1 if quantized else 2
    pad = 32 // item
    cols_pad = ((cols + pad - 1) // pad) * pad
    # Manual sync for the quantised DMA-store path (see the module docstring).
    # r1_c2: the 16-bit DMA-store path is restructured the same way as the
    # quantised path -- both row-tile loads are issued before either scatter,
    # one MTE2 drain covers both loads, and one MTE3 drain covers both
    # scatters -- so the small shapes stop serialising load/store/load/store.
    manual = quantized
    manual16 = (not quantized) and store_dma and rows >= 2
    # Stage the block's slots with one descriptor instead of one scalar GM read
    # per row: the per-row reads are what the store loop stalls on (measured
    # 14.42 -> 12.04 us on the 4096x512 fp8 case, interleaved A/B).  A copy
    # narrower than 32 B would be rounded up by the backend
    # (TRAP-950-partial-gm2ub-load), so a block under four rows keeps them.
    slot_dma = manual and rows * 8 >= 32
    slot16 = manual16 and rows > 8

    @T.macro
    def load(X, x_ub, rb, cb, eid):
        """Stage this block's rows of one tensor into UB with one descriptor."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        c0 = cb * cols
        T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols], l2_cache_ctrl="NOTALLOC_KEEP")
        if manual:
            T.ascend_set_flag("MTE2_V", eid)

    @T.macro
    def convert(scale, x_ub, x8_ub, eid):
        """Divide by the scale and narrow to e4m3 in the vector pipe.

        The explicit clamp is load bearing, not belt and braces: __ASC_SATFINITE
        maps +-1000 / +-inf to NaN, and a min/max chain maps NaN to +-448, so
        neither reproduces torch's ``clamp(-448, 448)`` (L0-5 fails without it).
        """
        if manual:
            T.ascend_wait_flag("MTE2_V", eid)
        with T.SimtVF(threads=threads):
            for i, c in T.Parallel(rows, cols):
                x8_ub[i, c] = T.cast(
                    T.clamp(
                        T.cast(x_ub[i, c], "float32") / scale, -_FP8_MAX, _FP8_MAX
                    ),
                    cache_dtype,
                )
        if manual:
            T.ascend_set_flag("V_MTE3", eid)

    @T.macro
    def scatter(XPages, x8_ub, slot_ub, Slots, rb, cb, eid):
        """Store one row segment per named slot; no ordering between rows."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        one_row = T.min(nr, 1)  # provably 1, but never folded into a literal
        c0 = cb * cols
        if manual:
            T.ascend_wait_flag("V_MTE3", eid)
        for i in T.unroll(rows):
            if row0 + i < tokens:
                if slot_dma:
                    slot = T.cast(slot_ub[i], slot_dtype)
                else:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                if slot >= 0:
                    T.assume((slot >= 0) and (slot < physical_tokens))
                    T.copy(
                        x8_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )

    if quantized:

        slot_a = rows * 8 >= 32
        slot_b = slot_a  # same tile height

        @T.macro
        def scatter_guarded(XPages, x8_ub, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_a:
                        slot = T.cast(slot_ub[i], slot_dtype)
                    else:
                        slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.assume((slot >= 0) and (slot < physical_tokens))
                        T.copy(
                            x8_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + 1, c0 : c0 + cols],
                            l2_cache_ctrl=_WRITE_L2,
                        )

        @T.macro
        def scatter_full(XPages, x8_ub, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if slot_a:
                    slot = T.cast(slot_ub[i], slot_dtype)
                else:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                if slot >= 0:
                    T.assume((slot >= 0) and (slot < physical_tokens))
                    T.copy(
                        x8_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + 1, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )

        @T.macro
        def scatter_guarded_o(XPages, x8_ub, off, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_a:
                        slot = T.cast(slot_ub[i], slot_dtype)
                    else:
                        slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.assume((slot >= 0) and (slot < physical_tokens))
                        T.copy(
                            x8_ub[off + i : off + i + 1, 0:cols],
                            XPages[slot : slot + 1, c0 : c0 + cols],
                            l2_cache_ctrl=_WRITE_L2,
                        )

        @T.macro
        def scatter_full_o(XPages, x8_ub, off, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if slot_a:
                    slot = T.cast(slot_ub[i], slot_dtype)
                else:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                if slot >= 0:
                    T.assume((slot >= 0) and (slot < physical_tokens))
                    T.copy(
                        x8_ub[off + i : off + i + 1, 0:cols],
                        XPages[slot : slot + 1, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )

        @T.macro
        def scatter_pair_full(KPages, VPages, x8_k, x8_v, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if slot_a:
                    slot = T.cast(slot_ub[i], slot_dtype)
                else:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                if slot >= 0:
                    T.assume((slot >= 0) and (slot < physical_tokens))
                    T.copy(x8_k[i : i + 1, 0:cols], KPages[slot : slot + 1, c0 : c0 + cols], l2_cache_ctrl=_WRITE_L2)
                    T.copy(x8_v[i : i + 1, 0:cols], VPages[slot : slot + 1, c0 : c0 + cols], l2_cache_ctrl=_WRITE_L2)

        @T.macro
        def scatter_pair_guarded(KPages, VPages, x8_k, x8_v, slot_ub, Slots, row0, c0):
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_a:
                        slot = T.cast(slot_ub[i], slot_dtype)
                    else:
                        slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.assume((slot >= 0) and (slot < physical_tokens))
                        T.copy(x8_k[i : i + 1, 0:cols], KPages[slot : slot + 1, c0 : c0 + cols], l2_cache_ctrl=_WRITE_L2)
                        T.copy(x8_v[i : i + 1, 0:cols], VPages[slot : slot + 1, c0 : c0 + cols], l2_cache_ctrl=_WRITE_L2)

        @T.prim_func
        def _fp8_m2(
            K: T.Tensor((tokens, row_width), in_dtype),
            V: T.Tensor((tokens, row_width), in_dtype),
            KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            Slots: T.Tensor((tokens,), "int64"),
            KScale: T.Tensor((1,), "float32"),
            VScale: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(T.ceildiv(tokens, rows * 2) * nchunks) as bx:
                rb = bx // nchunks
                cb = bx % nchunks
                row0 = rb * rows * 2
                c0 = cb * cols
                slot_ub_a = T.alloc_shared((rows,), "int64")
                x_ub_a = T.alloc_shared((rows * 2, cols_pad), in_dtype)
                x8_a = T.alloc_shared((rows * 2, cols_pad), cache_dtype)
                slot_ub_b = T.alloc_shared((rows,), "int64")
                x_ub_b = T.alloc_shared((rows * 2, cols_pad), in_dtype)
                x8_b = T.alloc_shared((rows * 2, cols_pad), cache_dtype)
                ks_val = KScale[0]
                vs_val = VScale[0]
                nr_0 = T.min(rows, tokens - (row0 + rows * 0))
                if slot_a:
                    T.copy(Slots[row0 + rows * 0 : row0 + rows * 0 + nr_0], slot_ub_a[0:nr_0])
                    T.ascend_set_flag("MTE2_S", 2)
                T.copy(K[row0 + rows * 0 : row0 + rows * 0 + nr_0, c0 : c0 + cols], x_ub_a[0:nr_0, 0:cols])
                T.copy(V[row0 + rows * 0 : row0 + rows * 0 + nr_0, c0 : c0 + cols], x_ub_a[rows:rows + nr_0, 0:cols])
                T.ascend_set_flag("MTE2_V", 0)
                if row0 + rows * 1 < tokens:
                    nr_1 = T.min(rows, tokens - (row0 + rows * 1))
                    if slot_a:
                        T.copy(Slots[row0 + rows * 1 : row0 + rows * 1 + nr_1], slot_ub_b[0:nr_1])
                        T.ascend_set_flag("MTE2_S", 3)
                    T.copy(K[row0 + rows * 1 : row0 + rows * 1 + nr_1, c0 : c0 + cols], x_ub_b[0:nr_1, 0:cols])
                    T.copy(V[row0 + rows * 1 : row0 + rows * 1 + nr_1, c0 : c0 + cols], x_ub_b[rows:rows + nr_1, 0:cols])
                    T.ascend_set_flag("MTE2_V", 1)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimtVF(threads=threads):
                    for i, c in T.Parallel(rows * 2, cols):
                        sc = T.if_then_else(i < rows, ks_val, vs_val)
                        x8_a[i, c] = T.cast(T.clamp(T.cast(x_ub_a[i, c], "float32") / sc, -_FP8_MAX, _FP8_MAX), cache_dtype)
                T.ascend_set_flag("V_MTE3", 0)
                if row0 + rows * 1 < tokens:
                    T.ascend_wait_flag("MTE2_V", 1)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows * 2, cols):
                            sc = T.if_then_else(i < rows, ks_val, vs_val)
                            x8_b[i, c] = T.cast(T.clamp(T.cast(x_ub_b[i, c], "float32") / sc, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 1)
                if slot_a:
                    T.ascend_wait_flag("MTE2_S", 2)
                T.ascend_wait_flag("V_MTE3", 0)
                if row0 + rows * 0 + rows <= tokens:
                    scatter_full_o(KPages, x8_a, 0, slot_ub_a, Slots, row0 + rows * 0, c0)
                    scatter_full_o(VPages, x8_a, rows, slot_ub_a, Slots, row0 + rows * 0, c0)
                else:
                    scatter_guarded_o(KPages, x8_a, 0, slot_ub_a, Slots, row0 + rows * 0, c0)
                    scatter_guarded_o(VPages, x8_a, rows, slot_ub_a, Slots, row0 + rows * 0, c0)
                if row0 + rows * 1 < tokens:
                    if slot_a:
                        T.ascend_wait_flag("MTE2_S", 3)
                    T.ascend_wait_flag("V_MTE3", 1)
                    if row0 + rows * 1 + rows <= tokens:
                        scatter_full_o(KPages, x8_b, 0, slot_ub_b, Slots, row0 + rows * 1, c0)
                        scatter_full_o(VPages, x8_b, rows, slot_ub_b, Slots, row0 + rows * 1, c0)
                    else:
                        scatter_guarded_o(KPages, x8_b, 0, slot_ub_b, Slots, row0 + rows * 1, c0)
                        scatter_guarded_o(VPages, x8_b, rows, slot_ub_b, Slots, row0 + rows * 1, c0)
                T.ascend_pipe_barrier("PIPE_MTE3")

        @T.prim_func
        def _fp8_d4(
            K: T.Tensor((tokens, row_width), in_dtype),
            V: T.Tensor((tokens, row_width), in_dtype),
            KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            Slots: T.Tensor((tokens,), "int64"),
            KScale: T.Tensor((1,), "float32"),
            VScale: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(T.ceildiv(tokens, rows * 4) * nchunks) as bx:
                rb = bx // nchunks
                cb = bx % nchunks
                row0 = rb * rows * 4
                c0 = cb * cols
                slot_ub_a = T.alloc_shared((rows,), "int64")
                x_ub_ka = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_ka = T.alloc_shared((rows, cols_pad), cache_dtype)
                x_ub_va = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_va = T.alloc_shared((rows, cols_pad), cache_dtype)
                slot_ub_b = T.alloc_shared((rows,), "int64")
                x_ub_kb = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_kb = T.alloc_shared((rows, cols_pad), cache_dtype)
                x_ub_vb = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_vb = T.alloc_shared((rows, cols_pad), cache_dtype)
                ks_val = KScale[0]
                vs_val = VScale[0]
                nr_0 = T.min(rows, tokens - (row0 + rows * 0))
                if slot_a:
                    T.copy(Slots[row0 + rows * 0 : row0 + rows * 0 + nr_0], slot_ub_a[0:nr_0])
                    T.ascend_set_flag("MTE2_S", 2)
                T.copy(K[row0 + rows * 0 : row0 + rows * 0 + nr_0, c0 : c0 + cols], x_ub_ka[0:nr_0, 0:cols])
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(V[row0 + rows * 0 : row0 + rows * 0 + nr_0, c0 : c0 + cols], x_ub_va[0:nr_0, 0:cols])
                T.ascend_set_flag("MTE2_V", 1)
                if row0 + rows * 1 < tokens:
                    nr_1 = T.min(rows, tokens - (row0 + rows * 1))
                    if slot_a:
                        T.copy(Slots[row0 + rows * 1 : row0 + rows * 1 + nr_1], slot_ub_b[0:nr_1])
                        T.ascend_set_flag("MTE2_S", 3)
                    T.copy(K[row0 + rows * 1 : row0 + rows * 1 + nr_1, c0 : c0 + cols], x_ub_kb[0:nr_1, 0:cols])
                    T.ascend_set_flag("MTE2_V", 2)
                    T.copy(V[row0 + rows * 1 : row0 + rows * 1 + nr_1, c0 : c0 + cols], x_ub_vb[0:nr_1, 0:cols])
                    T.ascend_set_flag("MTE2_V", 3)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimtVF(threads=threads):
                    for i, c in T.Parallel(rows, cols):
                        x8_ka[i, c] = T.cast(T.clamp(T.cast(x_ub_ka[i, c], "float32") / ks_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("MTE2_V", 1)
                with T.SimtVF(threads=threads):
                    for i, c in T.Parallel(rows, cols):
                        x8_va[i, c] = T.cast(T.clamp(T.cast(x_ub_va[i, c], "float32") / vs_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                T.ascend_set_flag("V_MTE3", 1)
                if row0 + rows * 2 < tokens:
                    T.ascend_set_flag("V_MTE2", 6)
                if row0 + rows * 1 < tokens:
                    T.ascend_wait_flag("MTE2_V", 2)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_kb[i, c] = T.cast(T.clamp(T.cast(x_ub_kb[i, c], "float32") / ks_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 2)
                    T.ascend_wait_flag("MTE2_V", 3)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_vb[i, c] = T.cast(T.clamp(T.cast(x_ub_vb[i, c], "float32") / vs_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 3)
                if row0 + rows * 3 < tokens:
                    T.ascend_set_flag("V_MTE2", 7)
                if slot_a:
                    T.ascend_wait_flag("MTE2_S", 2)
                T.ascend_wait_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 1)
                if row0 + rows * 0 + rows <= tokens:
                    scatter_pair_full(KPages, VPages, x8_ka, x8_va, slot_ub_a, Slots, row0 + rows * 0, c0)
                else:
                    scatter_pair_guarded(KPages, VPages, x8_ka, x8_va, slot_ub_a, Slots, row0 + rows * 0, c0)
                if row0 + rows * 2 < tokens:
                    T.ascend_set_flag("MTE3_V", 4)
                if row0 + rows * 2 < tokens:
                    T.ascend_wait_flag("V_MTE2", 6)
                    nr_2 = T.min(rows, tokens - (row0 + rows * 2))
                    if slot_a:
                        T.copy(Slots[row0 + rows * 2 : row0 + rows * 2 + nr_2], slot_ub_a[0:nr_2])
                        T.ascend_set_flag("MTE2_S", 2)
                    T.copy(K[row0 + rows * 2 : row0 + rows * 2 + nr_2, c0 : c0 + cols], x_ub_ka[0:nr_2, 0:cols])
                    T.ascend_set_flag("MTE2_V", 0)
                    T.copy(V[row0 + rows * 2 : row0 + rows * 2 + nr_2, c0 : c0 + cols], x_ub_va[0:nr_2, 0:cols])
                    T.ascend_set_flag("MTE2_V", 1)
                if row0 + rows * 2 < tokens:
                    T.ascend_wait_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE3_V", 4)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_ka[i, c] = T.cast(T.clamp(T.cast(x_ub_ka[i, c], "float32") / ks_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("MTE2_V", 1)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_va[i, c] = T.cast(T.clamp(T.cast(x_ub_va[i, c], "float32") / vs_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 1)
                if row0 + rows * 1 < tokens:
                    if slot_a:
                        T.ascend_wait_flag("MTE2_S", 3)
                    T.ascend_wait_flag("V_MTE3", 2)
                    T.ascend_wait_flag("V_MTE3", 3)
                    if row0 + rows * 1 + rows <= tokens:
                        scatter_pair_full(KPages, VPages, x8_kb, x8_vb, slot_ub_b, Slots, row0 + rows * 1, c0)
                    else:
                        scatter_pair_guarded(KPages, VPages, x8_kb, x8_vb, slot_ub_b, Slots, row0 + rows * 1, c0)
                if row0 + rows * 3 < tokens:
                    T.ascend_set_flag("MTE3_V", 5)
                if row0 + rows * 3 < tokens:
                    T.ascend_wait_flag("V_MTE2", 7)
                    nr_3 = T.min(rows, tokens - (row0 + rows * 3))
                    if slot_a:
                        T.copy(Slots[row0 + rows * 3 : row0 + rows * 3 + nr_3], slot_ub_b[0:nr_3])
                        T.ascend_set_flag("MTE2_S", 3)
                    T.copy(K[row0 + rows * 3 : row0 + rows * 3 + nr_3, c0 : c0 + cols], x_ub_kb[0:nr_3, 0:cols])
                    T.ascend_set_flag("MTE2_V", 2)
                    T.copy(V[row0 + rows * 3 : row0 + rows * 3 + nr_3, c0 : c0 + cols], x_ub_vb[0:nr_3, 0:cols])
                    T.ascend_set_flag("MTE2_V", 3)
                if row0 + rows * 3 < tokens:
                    T.ascend_wait_flag("MTE2_V", 2)
                    T.ascend_wait_flag("MTE3_V", 5)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_kb[i, c] = T.cast(T.clamp(T.cast(x_ub_kb[i, c], "float32") / ks_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 2)
                    T.ascend_wait_flag("MTE2_V", 3)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_vb[i, c] = T.cast(T.clamp(T.cast(x_ub_vb[i, c], "float32") / vs_val, -_FP8_MAX, _FP8_MAX), cache_dtype)
                    T.ascend_set_flag("V_MTE3", 3)
                if row0 + rows * 2 < tokens:
                    if slot_a:
                        T.ascend_wait_flag("MTE2_S", 2)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 1)
                    if row0 + rows * 2 + rows <= tokens:
                        scatter_pair_full(KPages, VPages, x8_ka, x8_va, slot_ub_a, Slots, row0 + rows * 2, c0)
                    else:
                        scatter_pair_guarded(KPages, VPages, x8_ka, x8_va, slot_ub_a, Slots, row0 + rows * 2, c0)
                if row0 + rows * 3 < tokens:
                    if slot_a:
                        T.ascend_wait_flag("MTE2_S", 3)
                    T.ascend_wait_flag("V_MTE3", 2)
                    T.ascend_wait_flag("V_MTE3", 3)
                    if row0 + rows * 3 + rows <= tokens:
                        scatter_pair_full(KPages, VPages, x8_kb, x8_vb, slot_ub_b, Slots, row0 + rows * 3, c0)
                    else:
                        scatter_pair_guarded(KPages, VPages, x8_kb, x8_vb, slot_ub_b, Slots, row0 + rows * 3, c0)
                T.ascend_pipe_barrier("PIPE_MTE3")

        @T.prim_func
        def _fp8_2(
            K: T.Tensor((tokens, row_width), in_dtype),
            V: T.Tensor((tokens, row_width), in_dtype),
            KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            Slots: T.Tensor((tokens,), "int64"),
            KScale: T.Tensor((1,), "float32"),
            VScale: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(T.ceildiv(tokens, rows * 2) * nchunks) as bx:
                rb = bx // nchunks
                cb = bx % nchunks
                row0a = rb * rows * 2
                row0b = row0a + rows
                nra = T.min(rows, tokens - row0a)
                c0 = cb * cols

                slot_ub_a = T.alloc_shared((rows,), "int64")
                x_ub_ka = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_ka = T.alloc_shared((rows, cols_pad), cache_dtype)
                x_ub_va = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_va = T.alloc_shared((rows, cols_pad), cache_dtype)
                slot_ub_b = T.alloc_shared((rows,), "int64")
                x_ub_kb = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_kb = T.alloc_shared((rows, cols_pad), cache_dtype)
                x_ub_vb = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_vb = T.alloc_shared((rows, cols_pad), cache_dtype)

                # Tile A loads (and slots)
                if slot_a:
                    T.copy(Slots[row0a : row0a + nra], slot_ub_a[0:nra])
                    T.ascend_set_flag("MTE2_S", 2)
                T.copy(K[row0a : row0a + nra, c0 : c0 + cols], x_ub_ka[0:nra, 0:cols])
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(V[row0a : row0a + nra, c0 : c0 + cols], x_ub_va[0:nra, 0:cols])
                T.ascend_set_flag("MTE2_V", 1)

                # Tile B loads issued immediately: MTE2 streams B under A's conversion
                if row0b < tokens:
                    nrb_l = T.min(rows, tokens - row0b)
                    if slot_b:
                        T.copy(Slots[row0b : row0b + nrb_l], slot_ub_b[0:nrb_l])
                        T.ascend_set_flag("MTE2_S", 3)
                    T.copy(K[row0b : row0b + nrb_l, c0 : c0 + cols], x_ub_kb[0:nrb_l, 0:cols])
                    T.ascend_set_flag("MTE2_V", 2)
                    T.copy(V[row0b : row0b + nrb_l, c0 : c0 + cols], x_ub_vb[0:nrb_l, 0:cols])
                    T.ascend_set_flag("MTE2_V", 3)

                # Convert A
                ks_val = KScale[0]
                vs_val = VScale[0]
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimtVF(threads=threads):
                    for i, c in T.Parallel(rows, cols):
                        x8_ka[i, c] = T.cast(
                            T.clamp(
                                T.cast(x_ub_ka[i, c], "float32") / ks_val,
                                -_FP8_MAX,
                                _FP8_MAX,
                            ),
                            cache_dtype,
                        )
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("MTE2_V", 1)
                with T.SimtVF(threads=threads):
                    for i, c in T.Parallel(rows, cols):
                        x8_va[i, c] = T.cast(
                            T.clamp(
                                T.cast(x_ub_va[i, c], "float32") / vs_val,
                                -_FP8_MAX,
                                _FP8_MAX,
                            ),
                            cache_dtype,
                        )
                T.ascend_set_flag("V_MTE3", 1)

                # Convert B (queued on the vector pipe behind A)
                if row0b < tokens:
                    T.ascend_wait_flag("MTE2_V", 2)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_kb[i, c] = T.cast(
                                T.clamp(
                                    T.cast(x_ub_kb[i, c], "float32") / ks_val,
                                    -_FP8_MAX,
                                    _FP8_MAX,
                                ),
                                cache_dtype,
                            )
                    T.ascend_set_flag("V_MTE3", 2)
                    T.ascend_wait_flag("MTE2_V", 3)
                    with T.SimtVF(threads=threads):
                        for i, c in T.Parallel(rows, cols):
                            x8_vb[i, c] = T.cast(
                                T.clamp(
                                    T.cast(x_ub_vb[i, c], "float32") / vs_val,
                                    -_FP8_MAX,
                                    _FP8_MAX,
                                ),
                                cache_dtype,
                            )
                    T.ascend_set_flag("V_MTE3", 3)

                # Scatter A while vector converts B
                if slot_a:
                    T.ascend_wait_flag("MTE2_S", 2)
                T.ascend_wait_flag("V_MTE3", 0)
                if row0a + rows <= tokens:
                    scatter_full(KPages, x8_ka, slot_ub_a, Slots, row0a, c0)
                else:
                    scatter_guarded(KPages, x8_ka, slot_ub_a, Slots, row0a, c0)
                T.ascend_wait_flag("V_MTE3", 1)
                if row0a + rows <= tokens:
                    scatter_full(VPages, x8_va, slot_ub_a, Slots, row0a, c0)
                else:
                    scatter_guarded(VPages, x8_va, slot_ub_a, Slots, row0a, c0)

                # Scatter B
                if row0b < tokens:
                    if slot_b:
                        T.ascend_wait_flag("MTE2_S", 3)
                    T.ascend_wait_flag("V_MTE3", 2)
                    if row0b + rows <= tokens:
                        scatter_full(KPages, x8_kb, slot_ub_b, Slots, row0b, c0)
                    else:
                        scatter_guarded(KPages, x8_kb, slot_ub_b, Slots, row0b, c0)
                    T.ascend_wait_flag("V_MTE3", 3)
                    if row0b + rows <= tokens:
                        scatter_full(VPages, x8_vb, slot_ub_b, Slots, row0b, c0)
                    else:
                        scatter_guarded(VPages, x8_vb, slot_ub_b, Slots, row0b, c0)
                T.ascend_pipe_barrier("PIPE_MTE3")

        if manual:
            fn = _fp8_d4 if tiles_per_block == 4 else (_fp8_m2 if rows == 10 else _fp8_2)
            return tilelang.compile(
                fn,
                target="ascend",
                out_idx=[],
                pass_configs={"tl.enable_auto_schedule": False},
            )
        return tilelang.compile(_fp8, target="ascend", out_idx=[])

    @T.macro
    def load16(X, x_ub, rb, cb):
        """Stage this block's rows of one tensor (no sync)."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        c0 = cb * cols
        T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols], l2_cache_ctrl="NOTALLOC_KEEP")

    @T.macro
    def stage_slots16_scalar(slot_ub, Slots, rb):
        """Scalar slot reads for blocks narrower than the DMA granularity."""
        row0 = rb * rows
        for i in T.unroll(rows):
            if row0 + i < tokens:
                slot_ub[i] = Slots[row0 + i]

    @T.macro
    def scatter16(XPages, x_ub, slot_ub, Slots, rb, cb):
        """Scatter this block's rows (no per-row drain; slots already staged)."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        one_row = T.min(nr, 1)
        c0 = cb * cols
        for i in T.unroll(rows):
            if row0 + i < tokens:
                slot = T.cast(slot_ub[i], slot_dtype)
                if slot >= 0:
                    T.assume((slot >= 0) and (slot < physical_tokens))
                    T.copy(
                        x_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )

    @T.macro
    def one_16bit(X, XPages, Slots, rb, cb, eid):
        """Stage this block's rows of one tensor, then scatter them."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        one_row = T.min(nr, 1)  # provably 1, but never folded into a literal
        c0 = cb * cols
        x_ub = T.alloc_shared((rows, cols_pad), in_dtype)
        T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols], l2_cache_ctrl="NOTALLOC_KEEP")
        if store_dma:
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.assume((slot >= 0) and (slot < physical_tokens))
                        T.copy(
                            x_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                            l2_cache_ctrl=_WRITE_L2,
                        )
        else:
            slot_ub = T.alloc_shared((rows,), "int32")
            with T.SimtVF(threads=threads):
                for i in T.Parallel(rows):
                    slot_ub[i] = T.cast(Slots[T.min(row0 + i, tokens - 1)], slot_dtype)
                for i, c in T.Parallel(rows, cols):
                    slot = T.cast(slot_ub[i], slot_dtype)
                    if (row0 + i < tokens) and (slot >= 0):
                        XPages[slot, c0 + c] = x_ub[i, c]

    @T.prim_func
    def _16bit(
        K: T.Tensor((tokens, row_width), in_dtype),
        V: T.Tensor((tokens, row_width), in_dtype),
        KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
        VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
        Slots: T.Tensor((tokens,), "int64"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens, rows) * nchunks) as bx:
            if manual16:
                rb = bx // nchunks
                cb = bx % nchunks
                x_ub_k = T.alloc_shared((rows, cols_pad), in_dtype)
                x_ub_v = T.alloc_shared((rows, cols_pad), in_dtype)
                slot_ub = T.alloc_shared((rows,), "int64")
                if slot16:
                    row0_s = rb * rows
                    nr_s = T.min(rows, tokens - row0_s)
                    T.copy(Slots[row0_s : row0_s + nr_s], slot_ub[0:nr_s])
                    T.ascend_set_flag("MTE2_S", 2)
                load16(K, x_ub_k, rb, cb)
                T.ascend_set_flag("MTE2_MTE3", 0)
                load16(V, x_ub_v, rb, cb)
                T.ascend_set_flag("MTE2_MTE3", 1)
                if not slot16:
                    stage_slots16_scalar(slot_ub, Slots, rb)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                if slot16:
                    T.ascend_wait_flag("MTE2_S", 2)
                scatter16(KPages, x_ub_k, slot_ub, Slots, rb, cb)
                T.ascend_wait_flag("MTE2_MTE3", 1)
                scatter16(VPages, x_ub_v, slot_ub, Slots, rb, cb)
                T.ascend_pipe_barrier("PIPE_MTE3")
            else:
                one_16bit(K, KPages, Slots, bx // nchunks, bx % nchunks, 0)
                one_16bit(V, VPages, Slots, bx // nchunks, bx % nchunks, 1)

    if manual16:
        return tilelang.compile(
            _16bit,
            target="ascend",
            out_idx=[],
            pass_configs={"tl.enable_auto_schedule": False},
        )
    return tilelang.compile(_16bit, target="ascend", out_idx=[])


def _paged_cache_write_kernel(heads_kv, dim, physical_tokens, in_dtype, cache_dtype):
    """Frozen factory: geometry and dtypes in, ``(block_rows, block_cols)`` out."""
    if in_dtype not in _IN_DTYPES:
        raise ValueError(f"dtype: input dtype {in_dtype!r} is not one of {_IN_DTYPES}")
    if cache_dtype != _FP8_E4M3FN and cache_dtype != in_dtype:
        raise ValueError(
            f"dtype: cache dtype {cache_dtype!r} is neither {_FP8_E4M3FN!r} "
            f"nor the input dtype {in_dtype!r}"
        )

    def _func(block_rows, block_cols, tiles_per_block=2):
        return _build(
            heads_kv,
            dim,
            physical_tokens,
            in_dtype,
            cache_dtype,
            block_cols,
            block_rows,
            tiles_per_block,
        )

    return _func


def pick_config(tokens, heads_kv, dim, physical_tokens, in_dtype, cache_dtype):
    """Row-tile height, whole row per DMA.

    16-bit keeps the round-2 policy (``tokens / 32`` rows, capped at 32): prefill
    runs at the HBM ceiling and everything below it is launch bound, so nothing
    there was retuned.

    The quantised build spreads its blocks over the 56 vector cores: it takes the
    smallest whole number of waves that fits the tile cap and then fills it, so
    no wave leaves cores idle, and rounds the tile into the family that measured
    fast (table in the round-1 log of ``opt_log.md``).
    """
    row_width = heads_kv * dim
    quantized = cache_dtype == _FP8_E4M3FN
    if not quantized:
        rows = max(1, -(-tokens // 32))
        rows = min(rows, 16)
        rows = min(rows, max(1, tokens // 4))
        # Tiny 16-bit calls are launch/dispatch bound: target ~32 KiB of K+V
        # traffic per block (rows*row_width*8 B), which measured faster for the
        # 64-token decode (4 rows, 16 blocks) and the 256-token step (8 rows)
        # without moving the 8192-token prefill. Keep the fallback whenever the
        # tail would make the slot DMA narrower than its 32 B granularity.
        if tokens <= 256:
            target = max(1, 32768 // (8 * row_width))
            tiny = min(16, target, max(1, tokens // 4))
            tail = tokens % tiny if tiny else 0
            if tiny < 4 or tail == 0 or tail >= 4:
                rows = tiny
        return rows, row_width, 2
    waves = max(1, -(-tokens // (_VECTOR_CORES * _FP8_MAX_ROWS)))
    nblocks = _VECTOR_CORES * waves
    total = max(1, -(-tokens // nblocks))
    total = min(total, _FP8_MAX_ROWS)
    total = ((total + 7) // 16) * 16 + 8
    total = min(total, _FP8_MAX_ROWS, max(1, tokens))
    rows = max(1, total // 2)
    # Two-tile blocks (2*rows rows each). When that needs a second wave on
    # the 56 vector cores (57..112 blocks), a four-tile block with the same
    # tile height folds the two waves into one continuous 4-tile pipeline.
    blocks2 = -(-tokens // (2 * rows))
    tpb = 4 if (rows >= 16 and _VECTOR_CORES < blocks2 <= 2 * _VECTOR_CORES) else 2
    if row_width == 512 and 640 <= tokens <= 1120:
        rows = 10
        tpb = 2
    return rows, row_width, tpb

class AscendPagedKVCacheWriteKernel(Kernel, PagedKVCacheWriteFwdInterface):
    """Write each token's key and value rows into the page-pool row its slot names."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: PagedKVCacheWriteCall) -> Optional[str]:
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16 rows"
        if call.cache_dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
            return "requires a float16, bfloat16 or float8_e4m3fn page pool"
        if call.cache_dtype is not torch.float8_e4m3fn and call.cache_dtype != call.dtype:
            return "requires a page pool of the call's own dtype, or float8_e4m3fn"
        if min(call.heads_kv, call.dim, call.page_size, call.num_pages) <= 0:
            return "requires positive head, dimension, page-size and page counts"
        if call.row_width < 2:
            return "requires a row of at least two elements"
        return super().refusal(call)

    def __init__(self, call: PagedKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.in_dtype, self.cache_dtype = call.dtype, call.cache_dtype
        self.row_width, self.physical_tokens = call.row_width, call.physical_tokens
        self.quantized = call.quantized
        self.in_dtype_str = self.dtype_to_str(call.dtype)
        self.cache_dtype_str = self.dtype_to_str(call.cache_dtype)

    def forward(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        slot_mapping: torch.Tensor,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """Write the rows the slots name into both pools; see the interface for the contract."""
        self._require_devices(k=k, v=v, k_pages=k_pages, v_pages=v_pages, slot_mapping=slot_mapping)
        # A call of no tokens writes nothing, and a zero-extent program is not a legal one,
        # so it is answered here rather than compiled.
        tokens = k.shape[0]
        if tokens == 0:
            return
        if k.dtype != self.in_dtype or v.dtype != self.in_dtype:
            raise ValueError("k and v must hold the specialization's row dtype")
        if k_pages.dtype != self.cache_dtype or v_pages.dtype != self.cache_dtype:
            raise ValueError("the page pools must hold the specialization's cache dtype")
        if slot_mapping.dtype != torch.int64:
            raise ValueError("slot_mapping must be int64")
        if k.shape[1:] != (self.call.heads_kv, self.call.dim) or v.shape != k.shape:
            raise ValueError("k and v must hold (tokens, heads_kv, dim) rows")
        if k_pages.shape[1:] != (self.call.page_size, self.call.heads_kv, self.call.dim):
            raise ValueError("k_pages must hold (num_pages, page_size, heads_kv, dim)")
        if v_pages.shape != k_pages.shape:
            raise ValueError("k_pages and v_pages must be one page pool's shape")
        if slot_mapping.numel() != tokens:
            raise ValueError("slot_mapping holds one row index per token")
        if self.quantized and (k_scale is None or v_scale is None):
            raise ValueError("a float8_e4m3fn page pool requires both scales")
        if not self.quantized and (k_scale is not None or v_scale is not None):
            raise ValueError("only a float8_e4m3fn page pool takes scales")
        # The slot indexes the pool as one flat run of rows, so both pools are handed over
        # as rows of row_width elements; the views write through to the pools themselves.
        rows, cols, tiles_per_block = pick_config(
            tokens,
            self.call.heads_kv,
            self.call.dim,
            self.physical_tokens,
            self.in_dtype_str,
            self.cache_dtype_str,
        )
        compiled = _paged_cache_write_kernel(
            self.call.heads_kv,
            self.call.dim,
            self.physical_tokens,
            self.in_dtype_str,
            self.cache_dtype_str,
        )(rows, cols, tiles_per_block)
        args = [
            k.view(tokens, self.row_width),
            v.view(tokens, self.row_width),
            k_pages.view(self.physical_tokens, self.row_width),
            v_pages.view(self.physical_tokens, self.row_width),
            slot_mapping,
        ]
        if self.quantized:
            args += [k_scale, v_scale]
        compiled(*args)


register_kernel_type("PagedKVCacheWriteFwdOp", "ascend", AscendPagedKVCacheWriteKernel)

"""Pipelined double-buffered variant of ``ssd_passing_simd_l2`` (gate ``TILEOPS_SSD_L2_PIPE``).

Same full chunk-plane UB + SimdVF image, but the chunk plane is cut in two halves
and double-buffered (x0/x1, y0/y1).  Both X slabs are issued as DMA up front, then
slab 0's SimdVF runs while slab 1's X load is in flight, slab 0's Y store is issued
before slab 1's SimdVF, and slab 1's Y store follows.  This is meant to overlap the
L2 Y store with the HBM X read (the flat fp32 case reads 33.5 MiB and stores
33.5 MiB; with the monolithic builder they are serialised).

Arithmetic is unchanged: the same chunk order, the same per-chunk ops, the state
carried through ``state`` UB between the two SimdVF halves.  Expected bit-identical
to ``ssd_passing_simd_l2``.

New file only; default 0 gate; no default file is touched.
"""

import functools

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.ascend.mamba.ssd_passing_simd import _UB_BUDGET, _cols_for

__all__ = ["passing_simd_pipe"]


@functools.lru_cache(maxsize=64)
def passing_simd_pipe(
    batch,
    chunks,
    heads,
    width,
    dtype,
    initial,
    blocks=None,
    fast_exp=False,
    store_l2=0,
    cols=0,
):
    auto_cols = _cols_for(chunks, width, dtype)
    if auto_cols == 0 or chunks % 2:
        return None
    if cols:
        elem = 4 if dtype == "float32" else 2
        need = chunks * cols * (elem + 4) + 2 * cols * 4 + chunks * 8
        if cols > width or width % cols or cols % 64 or need > _UB_BUDGET:
            return None
    else:
        cols = auto_cols
    half = chunks // 2
    tiles = width // cols
    works = batch * heads * tiles
    if blocks is None:
        blocks = works
    nseg = cols // 64
    unroll = 4 if nseg % 4 == 0 else 2 if nseg % 2 == 0 else 1
    TUN = tuple(range(unroll))

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            x0 = T.alloc_shared((half, cols), dtype)
            x1 = T.alloc_shared((half, cols), dtype)
            y0 = T.alloc_shared((half, cols), "float32")
            y1 = T.alloc_shared((half, cols), "float32")
            state = T.alloc_shared((cols,), "float32")
            dA = T.alloc_shared((chunks,), "float32")
            scale = T.alloc_shared((chunks,), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    T.copy(X[b, 0:half, base : base + cols], x0)
                    T.copy(X[b, half:chunks, base : base + cols], x1)
                    T.copy(A[b, h, 0:chunks], dA)
                    if initial:
                        T.copy(Init[b, base : base + cols], state)
                    if not fast_exp:
                        with T.SimtVF(threads=256):
                            for c in T.Parallel(chunks):
                                scale[c] = T.exp(dA[c])
                    # ---- slab 0 (chunks 0..half-1) ----
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        sv = tuple(T.simd.alloc_local(1, "float32") for _ in range(unroll))
                        for g in T.serial(nseg // unroll):
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                if initial:
                                    sv[t][0] = T.simd.vld(state[n])
                                else:
                                    sv[t][0] = T.simd.vdup(T.float32(0), "float32")
                            for c in T.serial(half):
                                if fast_exp:
                                    decay = T.simd.vexp(T.simd.vld(dA[c], dist="BRC_B32"))
                                else:
                                    decay = T.simd.vld(scale[c], dist="BRC_B32")
                                for t in TUN:
                                    n = (g * unroll + t) * 64
                                    T.simd.vsts(y0[c, n], sv[t][0], full)
                                    if dtype == "float32":
                                        xv = T.simd.vld(x0[c, n])
                                    else:
                                        xv = T.simd.vcvt(
                                            T.simd.vld(x0[c, n], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    T.simd.vmadd(sv[t][0], decay, xv, full)
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                T.simd.vsts(state[n], sv[t][0], full)
                    T.copy(
                        y0,
                        Y[b, 0:half, base : base + cols],
                        l2_cache_ctrl=store_l2,
                    )
                    # ---- slab 1 (chunks half..chunks-1) ----
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        sv = tuple(T.simd.alloc_local(1, "float32") for _ in range(unroll))
                        for g in T.serial(nseg // unroll):
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                sv[t][0] = T.simd.vld(state[n])
                            for c in T.serial(half):
                                if fast_exp:
                                    decay = T.simd.vexp(
                                        T.simd.vld(dA[half + c], dist="BRC_B32")
                                    )
                                else:
                                    decay = T.simd.vld(scale[half + c], dist="BRC_B32")
                                for t in TUN:
                                    n = (g * unroll + t) * 64
                                    T.simd.vsts(y1[c, n], sv[t][0], full)
                                    if dtype == "float32":
                                        xv = T.simd.vld(x1[c, n])
                                    else:
                                        xv = T.simd.vcvt(
                                            T.simd.vld(x1[c, n], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    T.simd.vmadd(sv[t][0], decay, xv, full)
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                T.simd.vsts(state[n], sv[t][0], full)
                    T.copy(
                        y1,
                        Y[b, half:chunks, base : base + cols],
                        l2_cache_ctrl=store_l2,
                    )
                    T.copy(state, Final[b, base : base + cols], l2_cache_ctrl=store_l2)

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])

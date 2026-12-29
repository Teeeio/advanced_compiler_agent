"""Exp-dedupe variant of ``ssd_passing_simd_mh_l2`` (gate ``TILEOPS_SSD_EXP``).

Copy-on-write of the multi-head simd builder.  The only change is the decay exp
schedule when ``fast_exp`` is on and a work covers whole heads (multi):

  * ``exp_opt=0``: byte-identical schedule to ``ssd_passing_simd_mh_l2`` (the
    1p3b fp16/bf16 path recomputes the same scalar ``vexp`` once per 64-column
    group, i.e. twice per head per chunk = 64 vexp per block at cols=256).
  * ``exp_opt=1``: compute each head's vexp once per chunk into a local vector
    register and reuse it for every 64-column group of that head (32 vexp/block
    at cols=256).  Same inputs, same instruction, same fp32 register -> expected
    bit-identical.
  * ``exp_opt=2``: diagnostic only, no exp at all (decay = dA directly); used to
    bound the exp share in the per-block work.  Never selected by default.

Everything else (work mapping, copies, arithmetic order) is unchanged.
"""

import functools

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.ascend.mamba.ssd_passing_simd import _UB_BUDGET, _cols_for

__all__ = ["passing_simd_mh_e"]


@functools.lru_cache(maxsize=64)
def passing_simd_mh_e(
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
    exp_opt=1,
):
    if width < 64 or width % 64:
        return None
    if not cols:
        cols = _cols_for(chunks, width, dtype)
        if cols == 0:
            return None
    elem = 4 if dtype == "float32" else 2
    need = chunks * cols * (elem + 4) + 2 * cols * 4 + chunks * 8
    if cols % 64 or need > _UB_BUDGET:
        return None
    if cols <= width:
        if width % cols:
            return None
        multi = False
        hcnt = 1
        tiles = width // cols
        works = batch * heads * tiles
    else:
        if cols % width or heads % (cols // width):
            return None
        multi = True
        hcnt = cols // width
        tiles = heads // hcnt
        works = batch * tiles
    if blocks is None:
        blocks = works
    nseg = cols // 64
    unroll = 4 if nseg % 4 == 0 else 2 if nseg % 2 == 0 else 1
    TUN = tuple(range(unroll))
    # groups (64 columns) per head
    gper = width // 64
    # Can a Python-level group -> head mapping be resolved at trace time?
    reuse = bool(multi and fast_exp and exp_opt and gper > 1 and unroll % gper == 0)
    nh_per_g = unroll // gper if reuse else 0
    HK = tuple(range(nh_per_g))

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            xbuf = T.alloc_shared((chunks, cols), dtype)
            ybuf = T.alloc_shared((chunks, cols), "float32")
            state = T.alloc_shared((cols,), "float32")
            dA = T.alloc_shared((hcnt, chunks), "float32")
            scale = T.alloc_shared((hcnt, chunks), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    if multi:
                        b = work // tiles
                        wr = work % tiles
                        base = wr * cols
                        h0 = wr * hcnt
                    else:
                        b = work // (heads * tiles)
                        h = work // tiles % heads
                        base = h * width + work % tiles * cols
                        h0 = h
                    T.copy(X[b, 0:chunks, base : base + cols], xbuf)
                    T.copy(A[b, h0 : h0 + hcnt, 0:chunks], dA)
                    if initial:
                        T.copy(Init[b, base : base + cols], state)
                    if not fast_exp:
                        with T.SimtVF(threads=256):
                            for hh, c in T.Parallel(hcnt, chunks):
                                scale[hh, c] = T.exp(dA[hh, c])
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        sv = tuple(T.simd.alloc_local(1, "float32") for _ in range(unroll))
                        if reuse:
                            dv = tuple(
                                T.simd.alloc_local(1, "float32") for _ in range(nh_per_g)
                            )
                        for g in T.serial(nseg // unroll):
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                if initial:
                                    sv[t][0] = T.simd.vld(state[n])
                                else:
                                    sv[t][0] = T.simd.vdup(T.float32(0), "float32")
                            for c in T.serial(chunks):
                                if not multi:
                                    if fast_exp:
                                        decay0 = T.simd.vexp(
                                            T.simd.vld(dA[0, c], dist="BRC_B32")
                                        )
                                    else:
                                        decay0 = T.simd.vld(scale[0, c], dist="BRC_B32")
                                else:
                                    if reuse:
                                        for hk in HK:
                                            if exp_opt == 1:
                                                dv[hk][0] = T.simd.vexp(
                                                    T.simd.vld(
                                                        dA[g * nh_per_g + hk, c],
                                                        dist="BRC_B32",
                                                    )
                                                )
                                            else:
                                                dv[hk][0] = T.simd.vld(
                                                    dA[g * nh_per_g + hk, c],
                                                    dist="BRC_B32",
                                                )
                                for t in TUN:
                                    n = (g * unroll + t) * 64
                                    if multi:
                                        if reuse:
                                            decay = dv[t // gper][0]
                                        elif fast_exp:
                                            decay = T.simd.vexp(
                                                T.simd.vld(dA[n // width, c], dist="BRC_B32")
                                            )
                                        else:
                                            decay = T.simd.vld(
                                                scale[n // width, c], dist="BRC_B32"
                                            )
                                    else:
                                        decay = decay0
                                    T.simd.vsts(ybuf[c, n], sv[t][0], full)
                                    if dtype == "float32":
                                        xv = T.simd.vld(xbuf[c, n])
                                    else:
                                        xv = T.simd.vcvt(
                                            T.simd.vld(xbuf[c, n], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    T.simd.vmadd(sv[t][0], decay, xv, full)
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                T.simd.vsts(state[n], sv[t][0], full)
                    T.copy(ybuf, Y[b, 0:chunks, base : base + cols], l2_cache_ctrl=store_l2)
                    T.copy(state, Final[b, base : base + cols], l2_cache_ctrl=store_l2)

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])

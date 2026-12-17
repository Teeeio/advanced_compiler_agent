"""Ascend dense GQA forward that also reports each query row's log-sum-exp.

The Cube path (D=128, S_kv a multiple of 128, no window or softcap) packs 128
query rows per block head-major and walks the KV sequence in 128-key tiles:
QK and PV run on the Cube engine under a one-tile Cube/Vector software
pipeline, the two AIV sub-cores run the online softmax as SIMD instructions,
and each block may run several query tiles back to back to amortise the block
dispatch.  The softmax keeps each block's running row maximum, rescale factor
and denominator as one 64-lane vector so the per-row bookkeeping costs a
handful of vector instructions rather than a pass over the rows, and it
scatters the probabilities straight into the compact NZ layout with ``vsstb``
so the Cube consumes them without an ND-to-NZ conversion pass.  When the KV
length is a multiple of 256 and the query rows tile evenly, two 128-key tiles
are processed as one 256-key block: its PV GEMM has K = 256 (the more efficient
shape), the online-softmax bookkeeping and the accumulator update run once per
pair, and an odd leftover tile takes the single-tile path.  Either way the
op writes the attention output and the natural-log log-sum-exp of every row.
Calls the Cube path cannot serve (other head sizes, windows, softcap) fall
back to the row-wise vector kernel below.
"""

from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
import torch

from tileops.backend._registry import register_kernel_type
from tileops._kernels.attention.call_spec import (
    AttentionCall,
    GQADenseFwdInterface,
)
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendGQADenseWithLSEKernel"]


def _make_cube_lse_pair_kernel(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    scale: float,
    softcap: float,
    is_causal: bool,
    pad_odd: bool = False,
):
    group = heads // heads_kv
    BM, BN, R = 128, 128, 64
    BN2 = 2 * BN
    span = BM // group
    padded_rows = -(-(seq_len_q * group) // BM) * BM
    blocks = batch * heads_kv
    tiles = padded_rows // BM
    kv_tiles = seq_len_kv // BN
    vec_dtype = f"{dtype}x128"

    @T.macro
    def softmax_pair_unmasked(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            dst1 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 128], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                x0 = S.vld(sc[slot, r, 0], "NORM")
                x1 = S.vld(sc[slot, r, 64], "NORM")
                x2 = S.vld(sc[slot, r, 128], "NORM")
                x3 = S.vld(sc[slot, r, 192], "NORM")
                rmax = S.vcmax(S.vmax(S.vmax(x0, x1, full), S.vmax(x2, x3, full), full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vmuls(S.vld(rowmax_ub[0], "NORM"), T.float32(scale), full)
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                a2, a3 = S.vld2(sc[slot, r, 128], "DINTLV_B32")
                e0 = S.vexpdif(S.vmuls(a0, T.float32(scale), full), m, full)
                e1 = S.vexpdif(S.vmuls(a1, T.float32(scale), full), m, full)
                e2 = S.vexpdif(S.vmuls(a2, T.float32(scale), full), m, full)
                e3 = S.vexpdif(S.vmuls(a3, T.float32(scale), full), m, full)
                rs = S.vcadd(S.vadd(S.vadd(e0, e1, full), S.vadd(e2, e3, full), full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mg01 = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                c2 = S.vcvt(e2, dtype, full, sat=False, part=0)
                c3 = S.vcvt(e3, dtype, full, sat=False, part=1)
                mg23 = S.vor(
                    T.reinterpret(c2, "uint16x128"),
                    T.reinterpret(c3, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mg01, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
                dst1 = S.vsstb(
                    T.reinterpret(mg23, vec_dtype),
                    dst1,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_pair_masked_aligned(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            dst1 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 128], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                vis = T.max(0, T.min(BN2, pos - step * BN2 + 1))
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x2 = S.vmuls(S.vld(sc[slot, r, 128], "NORM"), T.float32(scale), full)
                x3 = S.vmuls(S.vld(sc[slot, r, 192], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                x2 = S.vsel(x2, neg, S.update_mask(T.max(0, T.min(64, vis - 128)), 32))
                x3 = S.vsel(x3, neg, S.update_mask(T.max(0, T.min(64, vis - 192)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                S.vsts(sc[slot, r, 128], x2, full, "NORM_B32")
                S.vsts(sc[slot, r, 192], x3, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(S.vmax(x0, x1, full), S.vmax(x2, x3, full), full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                a2, a3 = S.vld2(sc[slot, r, 128], "DINTLV_B32")
                e0 = S.vexpdif(a0, m, full)
                e1 = S.vexpdif(a1, m, full)
                e2 = S.vexpdif(a2, m, full)
                e3 = S.vexpdif(a3, m, full)
                rs = S.vcadd(S.vadd(S.vadd(e0, e1, full), S.vadd(e2, e3, full), full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mg01 = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                c2 = S.vcvt(e2, dtype, full, sat=False, part=0)
                c3 = S.vcvt(e3, dtype, full, sat=False, part=1)
                mg23 = S.vor(
                    T.reinterpret(c2, "uint16x128"),
                    T.reinterpret(c3, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mg01, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
                dst1 = S.vsstb(
                    T.reinterpret(mg23, vec_dtype),
                    dst1,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_pair_masked_generic(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            dst1 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 128], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                if is_causal:
                    vis_expr = T.max(0, T.min(BN2, pos - step * BN2 + 1))
                else:
                    vis_expr = BN2
                vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x2 = S.vmuls(S.vld(sc[slot, r, 128], "NORM"), T.float32(scale), full)
                x3 = S.vmuls(S.vld(sc[slot, r, 192], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                x2 = S.vsel(x2, neg, S.update_mask(T.max(0, T.min(64, vis - 128)), 32))
                x3 = S.vsel(x3, neg, S.update_mask(T.max(0, T.min(64, vis - 192)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                S.vsts(sc[slot, r, 128], x2, full, "NORM_B32")
                S.vsts(sc[slot, r, 192], x3, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(S.vmax(x0, x1, full), S.vmax(x2, x3, full), full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                a2, a3 = S.vld2(sc[slot, r, 128], "DINTLV_B32")
                e0 = S.vexpdif(a0, m, full)
                e1 = S.vexpdif(a1, m, full)
                e2 = S.vexpdif(a2, m, full)
                e3 = S.vexpdif(a3, m, full)
                rs = S.vcadd(S.vadd(S.vadd(e0, e1, full), S.vadd(e2, e3, full), full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mg01 = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                c2 = S.vcvt(e2, dtype, full, sat=False, part=0)
                c3 = S.vcvt(e3, dtype, full, sat=False, part=1)
                mg23 = S.vor(
                    T.reinterpret(c2, "uint16x128"),
                    T.reinterpret(c3, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mg01, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
                dst1 = S.vsstb(
                    T.reinterpret(mg23, vec_dtype),
                    dst1,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_single_unmasked(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                x0 = S.vld(sc[slot, r, 0], "NORM")
                x1 = S.vld(sc[slot, r, 64], "NORM")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vmuls(S.vld(rowmax_ub[0], "NORM"), T.float32(scale), full)
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(S.vmuls(a0, T.float32(scale), full), m, full)
                e1 = S.vexpdif(S.vmuls(a1, T.float32(scale), full), m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mp = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mp, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_single_masked_aligned(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, tile_idx
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                vis = T.max(0, T.min(BN, pos - tile_idx * BN + 1))
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(a0, m, full)
                e1 = S.vexpdif(a1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mp = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mp, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_single_masked_generic(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, tile_idx
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst0 = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN2),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                if is_causal:
                    vis_expr = T.max(0, T.min(BN, pos - tile_idx * BN + 1))
                else:
                    vis_expr = BN
                vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                a0, a1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(a0, m, full)
                e1 = S.vexpdif(a1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                mp = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst0 = S.vsstb(
                    T.reinterpret(mp, vec_dtype),
                    dst0,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def init_state(acc, maximum, denom):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            S.vsts(maximum[0], neg_inf, full, "NORM_B32")
            S.vsts(denom[0], zero, full, "NORM_B32")

    @T.macro
    def finalize_state(acc, maximum, denom, outrow, lse_ub):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.vdup(T.float32(1.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            den = S.vld(denom[0], "NORM")
            mx = S.vld(maximum[0], "NORM")
            lse_v = S.vadd(S.vln(den, full), mx, full)
            pos = S.vcmps(den, T.float32(0.0), full, op="gt")
            lse_v = S.vsel(lse_v, neg_inf, pos)
            S.vsts(lse_ub[0], lse_v, full, "NORM_B32")
            inv = S.vdiv(one, den, full)
            S.vsts(denom[0], inv, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                inv_r = S.vld(denom[r], "BRC_B32")
                for d in range(0, dim, 64):
                    q = S.vmul(S.vld(acc[r, d], "NORM"), inv_r, full)
                    S.vsts(outrow[r, d], S.vcvt(q, dtype, full), full, "PK_B32")

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
    ):
        out = T.empty((batch, seq_len_q, heads, dim), dtype)
        lse = T.empty((batch, heads, seq_len_q), "float32")
        tasks = blocks * tiles
        per_block = 2 if tasks % 2 == 0 and tasks >= 4 * 28 else 1
        if group >= 4 and tasks % 4 == 0 and tasks >= 4 * 4 * 28:
            per_block = 4
        with T.MixedKernel(tasks // per_block) as (bx, sub):
            ql = T.alloc_l1((BM, dim), dtype)
            kl0 = T.alloc_l1((BN, dim), dtype)
            kl1 = T.alloc_l1((BN, dim), dtype)
            vl = T.alloc_l1((dim, BN2), dtype)
            pl = T.alloc_l1((BM, BN2), dtype)
            pls = T.alloc_l1((BM, BN), dtype)
            vls = T.alloc_l1((dim, BN), dtype)
            qk0 = T.alloc_l0c((BM, BN), "float32")
            qk1 = T.alloc_l0c((BM, BN), "float32")
            pv = T.alloc_l0c((BM, dim), "float32")
            sc = T.alloc_shared((2, R, BN2), "float32")
            P_nz = T.alloc_shared((2, R + 1, BN2), dtype)
            T.annotate_layout({P_nz: make_ascend_compact_nz_layout(P_nz)})
            acc = T.alloc_shared((R, dim), "float32")
            maximum = T.alloc_shared((R,), "float32")
            denom = T.alloc_shared((R,), "float32")
            alpha = T.alloc_shared((2, R), "float32")
            rowmax_ub = T.alloc_shared((R,), "float32")
            rowsum_ub = T.alloc_shared((R,), "float32")
            lse_ub = T.alloc_shared((R,), "float32")
            outrow = T.alloc_shared((R, dim), dtype)
            for ti in T.serial(per_block):
                task = bx * per_block + ti
                bh = task // tiles
                mt = tiles - 1 - task % tiles
                b = bh // heads_kv
                hk = bh % heads_kv

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(q[b, mt * BM : (mt + 1) * BM, hk, :], ql)
                elif BM % group == 0:
                    if (mt + 1) * span <= seq_len_q:
                        for gh in T.serial(group):
                            T.copy(
                                q[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                                ql[gh * span : (gh + 1) * span, :],
                            )
                    else:
                        for rr in T.serial(BM):
                            qi = mt * span + rr % span
                            hh = hk * group + rr // span
                            if qi < seq_len_q:
                                T.copy(q[b, qi, hh, :], ql[rr, :])
                else:
                    for rr in T.serial(BM):
                        qi = mt * span + rr % span
                        hh = hk * group + rr // span
                        if qi < seq_len_q:
                            T.copy(q[b, qi, hh, :], ql[rr, :])

                init_state(acc, maximum, denom)

                pos_max = (mt * BM + BM - 1) // group + seq_len_kv - seq_len_q
                count = T.min(kv_tiles, pos_max // BN + 1) if is_causal else kv_tiles
                if pad_odd:
                    full_pairs = (count + 1) // 2
                    has_tail = 0
                else:
                    full_pairs = count // 2
                    has_tail = count % 2

                for step in T.serial(full_pairs + 1):
                    if step > 0:
                        t = step - 1
                        s = t % 2
                        T.dual_copy(P_nz[s, 0:R, :], pl)
                        T.copy(v[b, t * BN2 : (t + 1) * BN2, hk, :], vl, transpose=True)
                        T.gemm(pl, vl, pv, transpose_B=True, clear_accum=True)
                        if t == 0:
                            T.dual_copy(pv, acc)
                        else:
                            T.dual_copy(pv, sc[s, :, 0:dim])
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                for r in range(R):
                                    weight = S.vld(alpha[s, r], "BRC_B32")
                                    for d in range(0, dim, 64):
                                        updated = S.alloc_var("float32")
                                        updated = S.vld(acc[r, d], "NORM")
                                        S.vmadd(
                                            updated,
                                            weight,
                                            S.vld(sc[s, r, d], "NORM"),
                                            full,
                                        )
                                        S.vsts(acc[r, d], updated, full, "NORM_B32")

                    if step < full_pairs:
                        T.copy(k[b, step * BN2 : step * BN2 + BN, hk, :], kl0)
                        T.copy(k[b, step * BN2 + BN : (step + 1) * BN2, hk, :], kl1)
                        T.gemm(ql, kl0, qk0, transpose_B=True, clear_accum=True)
                        T.gemm(ql, kl1, qk1, transpose_B=True, clear_accum=True)
                        T.dual_copy(qk0, sc[step % 2, :, 0:BN])
                        T.dual_copy(qk1, sc[step % 2, :, BN:BN2])
                        if is_causal and seq_len_q % span == 0:
                            if mt * span + seq_len_kv - seq_len_q >= (step + 1) * BN2 - 1:
                                softmax_pair_unmasked(
                                    sc, P_nz, maximum, denom, alpha,
                                    rowmax_ub, rowsum_ub, step % 2,
                                )
                            else:
                                softmax_pair_masked_aligned(
                                    sc, P_nz, maximum, denom, alpha,
                                    rowmax_ub, rowsum_ub, step % 2, sub, mt, step,
                                )
                        elif seq_len_q % span == 0:
                            softmax_pair_unmasked(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, step % 2,
                            )
                        else:
                            softmax_pair_masked_generic(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, step % 2, sub, mt, step,
                            )

                if has_tail == 1:
                    tsl = full_pairs % 2
                    tile_idx = full_pairs * 2
                    T.copy(k[b, tile_idx * BN : tile_idx * BN + BN, hk, :], kl0)
                    T.gemm(ql, kl0, qk0, transpose_B=True, clear_accum=True)
                    T.dual_copy(qk0, sc[tsl, :, 0:BN])
                    if is_causal and seq_len_q % span == 0:
                        if mt * span + seq_len_kv - seq_len_q >= (tile_idx + 1) * BN - 1:
                            softmax_single_unmasked(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, tsl,
                            )
                        else:
                            softmax_single_masked_aligned(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, tsl, sub, mt, tile_idx,
                            )
                    elif seq_len_q % span == 0:
                        softmax_single_unmasked(
                            sc, P_nz, maximum, denom, alpha,
                            rowmax_ub, rowsum_ub, tsl,
                        )
                    else:
                        softmax_single_masked_generic(
                            sc, P_nz, maximum, denom, alpha,
                            rowmax_ub, rowsum_ub, tsl, sub, mt, tile_idx,
                        )
                    T.dual_copy(P_nz[tsl, 0:R, 0:BN], pls)
                    T.copy(v[b, tile_idx * BN : tile_idx * BN + BN, hk, :], vls, transpose=True)
                    T.gemm(pls, vls, pv, transpose_B=True, clear_accum=True)
                    if full_pairs == 0:
                        T.dual_copy(pv, acc)
                    else:
                        T.dual_copy(pv, sc[tsl, :, 0:dim])
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            for r in range(R):
                                weight = S.vld(alpha[tsl, r], "BRC_B32")
                                for d in range(0, dim, 64):
                                    updated = S.alloc_var("float32")
                                    updated = S.vld(acc[r, d], "NORM")
                                    S.vmadd(
                                        updated,
                                        weight,
                                        S.vld(sc[tsl, r, d], "NORM"),
                                        full,
                                    )
                                    S.vsts(acc[r, d], updated, full, "NORM_B32")
                finalize_state(acc, maximum, denom, outrow, lse_ub)

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(
                        outrow,
                        out[b, mt * BM + sub * R : mt * BM + (sub + 1) * R, hk, :],
                    )
                elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
                    for j in T.serial(R // span):
                        gh = (sub * R) // span + j
                        T.copy(
                            outrow[j * span : (j + 1) * span, :],
                            out[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                        )
                else:
                    for r in T.serial(R):
                        local = sub * R + r
                        qi = mt * span + local % span
                        hh = hk * group + local // span
                        if qi < seq_len_q:
                            T.copy(outrow[r, :], out[b, qi, hh, :])

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(
                        lse_ub,
                        lse[b, hk, mt * BM + sub * R : mt * BM + (sub + 1) * R],
                    )
                elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
                    for j in T.serial(R // span):
                        gh = (sub * R) // span + j
                        T.copy(
                            lse_ub[j * span : (j + 1) * span],
                            lse[b, hk * group + gh, mt * span : (mt + 1) * span],
                        )
                else:
                    with T.SimtVF(threads=64):
                        for r in T.Parallel(R):
                            local = sub * R + r
                            qi = mt * span + local % span
                            hh = hk * group + local // span
                            if qi < seq_len_q:
                                lse[b, hh, qi] = lse_ub[r]
        return out, lse

    return tilelang.compile(
        main,
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


def _make_cube_lse_kernel(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    scale: float,
    softcap: float,
    is_causal: bool,
):
    """Cube flash-attention prefill that also reports the natural-log LSE.

    One mixed block owns ``BM`` packed query rows for one KV group and walks the
    KV sequence in ``BN`` tiles; each AIV sub-core keeps ``R = BM / 2`` rows.
    The softmax runs in two passes: the first scales and (for masked tiles)
    masks the scores back into ``sc`` and collects one row maximum per row in a
    ``R``-wide vector, the second turns the de-interleaved scores into
    exponentials, sums each row and stores the probabilities straight into a
    compact NZ buffer.  ``maximum``, ``denom`` and ``alpha`` are updated once
    per tile as full 64-lane vector operations.
    """
    group = heads // heads_kv
    BM, BN, R = 128, 128, 64
    span = BM // group
    padded_rows = -(-(seq_len_q * group) // BM) * BM
    blocks = batch * heads_kv
    tiles = padded_rows // BM
    kv_tiles = seq_len_kv // BN
    vec_dtype = f"{dtype}x128"

    # Softmax macros.  Pass 1 scales/masks the tile in place and records each
    # row's maximum; the row maximum, rescale factor and denominator vectors are
    # then updated for all R rows at once.  Pass 2 loads the rows back
    # de-interleaved (even/odd columns), so the two 64-lane exponential vectors
    # can be packed into one 128-lane dtype vector and written straight into
    # the compact NZ buffer with vsstb (stride = (R + 1) rows of C0 blocks).
    @T.macro
    def softmax_unmasked(sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN),
                dtype,
            )
            for r in range(R):
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                p0, p1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(p0, m, full)
                e1 = S.vexpdif(p1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                merged = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_masked_aligned(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                vis = T.max(0, T.min(BN, pos - step * BN + 1))
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                p0, p1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(p0, m, full)
                e1 = S.vexpdif(p1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                merged = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_masked_generic(
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot, 0, 0], "w", R + 1, BN),
                dtype,
            )
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                if is_causal:
                    vis_expr = T.max(0, T.min(BN, pos - step * BN + 1))
                else:
                    vis_expr = BN
                vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                x0 = S.vmuls(S.vld(sc[slot, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot, r, 64], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.update_mask(T.max(0, T.min(64, vis)), 32))
                x1 = S.vsel(x1, neg, S.update_mask(T.max(0, T.min(64, vis - 64)), 32))
                S.vsts(sc[slot, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[r], "BRC_B32")
                p0, p1 = S.vld2(sc[slot, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(p0, m, full)
                e1 = S.vexpdif(p1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                merged = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[0], l_new, full, "NORM_B32")

    @T.macro
    def init_state(acc, maximum, denom):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            S.vsts(maximum[0], neg_inf, full, "NORM_B32")
            S.vsts(denom[0], zero, full, "NORM_B32")
            for r in range(R):
                for d in range(0, dim, 64):
                    S.vsts(acc[r, d], zero, full, "NORM_B32")

    @T.macro
    def finalize_state(acc, maximum, denom, outrow, lse_ub):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.vdup(T.float32(1.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            den = S.vld(denom[0], "NORM")
            mx = S.vld(maximum[0], "NORM")
            lse_v = S.vadd(S.vln(den, full), mx, full)
            pos = S.vcmps(den, T.float32(0.0), full, op="gt")
            lse_v = S.vsel(lse_v, neg_inf, pos)
            S.vsts(lse_ub[0], lse_v, full, "NORM_B32")
            inv = S.vdiv(one, den, full)
            S.vsts(denom[0], inv, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                inv_r = S.vld(denom[r], "BRC_B32")
                for d in range(0, dim, 64):
                    q = S.vmul(S.vld(acc[r, d], "NORM"), inv_r, full)
                    S.vsts(outrow[r, d], S.vcvt(q, dtype, full), full, "PK_B32")

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
    ):
        out = T.empty((batch, seq_len_q, heads, dim), dtype)
        lse = T.empty((batch, heads, seq_len_q), "float32")
        tasks = blocks * tiles
        per_block = 2 if tasks % 2 == 0 and tasks >= 4 * 28 else 1
        if group >= 8 and tasks % 4 == 0 and tasks >= 4 * 4 * 28:
            per_block = 4
        with T.MixedKernel(tasks // per_block) as (bx, sub):
            ql = T.alloc_l1((BM, dim), dtype)
            kl = T.alloc_l1((BN, dim), dtype)
            vl = T.alloc_l1((dim, BN), dtype)
            pl = T.alloc_l1((BM, BN), dtype)
            qk = T.alloc_l0c((BM, BN), "float32")
            pv = T.alloc_l0c((BM, dim), "float32")
            sc = T.alloc_shared((2, R, dim), "float32")
            P_nz = T.alloc_shared((2, R + 1, BN), dtype)
            T.annotate_layout({P_nz: make_ascend_compact_nz_layout(P_nz)})
            acc = T.alloc_shared((R, dim), "float32")
            maximum = T.alloc_shared((R,), "float32")
            denom = T.alloc_shared((R,), "float32")
            alpha = T.alloc_shared((2, R), "float32")
            rowmax_ub = T.alloc_shared((R,), "float32")
            rowsum_ub = T.alloc_shared((R,), "float32")
            lse_ub = T.alloc_shared((R,), "float32")
            outrow = T.alloc_shared((R, dim), dtype)
            for ti in T.serial(per_block):
                task = bx * per_block + ti
                bh = task // tiles
                mt = tiles - 1 - task % tiles
                b = bh // heads_kv
                hk = bh % heads_kv

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(q[b, mt * BM : (mt + 1) * BM, hk, :], ql)
                elif BM % group == 0:
                    if (mt + 1) * span <= seq_len_q:
                        for gh in T.serial(group):
                            T.copy(
                                q[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                                ql[gh * span : (gh + 1) * span, :],
                            )
                    else:
                        for rr in T.serial(BM):
                            qi = mt * span + rr % span
                            hh = hk * group + rr // span
                            if qi < seq_len_q:
                                T.copy(q[b, qi, hh, :], ql[rr, :])
                else:
                    for rr in T.serial(BM):
                        qi = mt * span + rr % span
                        hh = hk * group + rr // span
                        if qi < seq_len_q:
                            T.copy(q[b, qi, hh, :], ql[rr, :])

                init_state(acc, maximum, denom)

                pos_max = (mt * BM + BM - 1) // group + seq_len_kv - seq_len_q
                count = T.min(kv_tiles, pos_max // BN + 1) if is_causal else kv_tiles

                for step in T.serial(count + 1):
                    # Run tile ``step - 1``'s PV before this tile's QK/softmax:
                    # the source order lets the probs-to-L1 copy for the previous
                    # tile overlap the vector softmax of the current tile instead
                    # of waiting behind it.
                    if step > 0:
                        t = step - 1
                        s = t % 2
                        T.dual_copy(P_nz[s, 0:R, :], pl)
                        T.copy(v[b, t * BN : (t + 1) * BN, hk, :], vl, transpose=True)
                        T.gemm(pl, vl, pv, transpose_B=True, clear_accum=True)
                        T.dual_copy(pv, sc[s, :, :])
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            for r in range(R):
                                weight = S.vld(alpha[s, r], "BRC_B32")
                                for d in range(0, dim, 64):
                                    updated = S.alloc_var("float32")
                                    updated = S.vld(acc[r, d], "NORM")
                                    S.vmadd(
                                        updated,
                                        weight,
                                        S.vld(sc[s, r, d], "NORM"),
                                        full,
                                    )
                                    S.vsts(acc[r, d], updated, full, "NORM_B32")

                    if step < count:
                        T.copy(k[b, step * BN : (step + 1) * BN, hk, :], kl)
                        T.gemm(ql, kl, qk, transpose_B=True, clear_accum=True)
                        T.dual_copy(qk, sc[step % 2, :, :])
                        if is_causal and seq_len_q % span == 0:
                            if mt * span + seq_len_kv - seq_len_q >= (step + 1) * BN - 1:
                                softmax_unmasked(
                                    sc, P_nz, maximum, denom, alpha,
                                    rowmax_ub, rowsum_ub, step % 2,
                                )
                            else:
                                softmax_masked_aligned(
                                    sc, P_nz, maximum, denom, alpha,
                                    rowmax_ub, rowsum_ub, step % 2, sub, mt, step,
                                )
                        elif seq_len_q % span == 0:
                            softmax_unmasked(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, step % 2,
                            )
                        else:
                            softmax_masked_generic(
                                sc, P_nz, maximum, denom, alpha,
                                rowmax_ub, rowsum_ub, step % 2, sub, mt, step,
                            )
                finalize_state(acc, maximum, denom, outrow, lse_ub)

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(
                        outrow,
                        out[b, mt * BM + sub * R : mt * BM + (sub + 1) * R, hk, :],
                    )
                elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
                    for j in T.serial(R // span):
                        gh = (sub * R) // span + j
                        T.copy(
                            outrow[j * span : (j + 1) * span, :],
                            out[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                        )
                else:
                    for r in T.serial(R):
                        local = sub * R + r
                        qi = mt * span + local % span
                        hh = hk * group + local // span
                        if qi < seq_len_q:
                            T.copy(outrow[r, :], out[b, qi, hh, :])

                if group == 1 and seq_len_q % BM == 0:
                    T.copy(
                        lse_ub,
                        lse[b, hk, mt * BM + sub * R : mt * BM + (sub + 1) * R],
                    )
                elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
                    for j in T.serial(R // span):
                        gh = (sub * R) // span + j
                        T.copy(
                            lse_ub[j * span : (j + 1) * span],
                            lse[b, hk * group + gh, mt * span : (mt + 1) * span],
                        )
                else:
                    with T.SimtVF(threads=64):
                        for r in T.Parallel(R):
                            local = sub * R + r
                            qi = mt * span + local % span
                            hh = hk * group + local // span
                            if qi < seq_len_q:
                                lse[b, hh, qi] = lse_ub[r]
        return out, lse

    return tilelang.compile(
        main,
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


def _make_gqa_lse_kernel(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    scale: float,
    softcap: float,
    window_size_left: int,
    window_size_right: int,
    is_causal: bool,
    num_blocks: int,
):
    """One query-head row per AI core; the KV sequence is walked in dense tiles."""
    # KV rows per tile. The shared K/V tile's row is ``dim`` elements, so 32B alignment
    # requires ``dim`` to be a multiple of 16 for a 16-bit dtype, which ``refusal`` names.
    # Measured on the llama-8b-short shape, 64- and 128-row tiles ran about 3x slower, so
    # the tile stays at the width where the row-wise dot product reads best.
    key_tile = 32
    group = heads // heads_kv
    tiles = (seq_len_kv + key_tile - 1) // key_tile
    tasks = batch * seq_len_q * heads
    grid = min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        out: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        lse: T.Tensor((batch, heads, seq_len_q), "float32"),
    ):
        with T.Kernel(grid) as bx:
            qv = T.alloc_shared((dim,), dtype)
            kt = T.alloc_shared((key_tile, dim), dtype)
            vt = T.alloc_shared((key_tile, dim), dtype)
            acc = T.alloc_shared((dim,), "float32")
            mx = T.alloc_shared((1,), "float32")
            sm = T.alloc_shared((1,), "float32")

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    h = task % heads
                    rest = task // heads
                    s = rest % seq_len_q
                    b = rest // seq_len_q
                    hkv = h // group
                    # Query row s sits at KV position p, bottom-right aligned with the KV
                    # sequence; the causal mask and both windows are read against it.
                    p = s + seq_len_kv - seq_len_q
                    lo = p - window_size_left if window_size_left >= 0 else 0
                    hi = p if is_causal else seq_len_kv - 1
                    if window_size_right >= 0:
                        hi = T.min(hi, p + window_size_right)

                    T.copy(q[b, s, h, :], qv)
                    with T.SimtVF(threads=64):
                        for d in T.Parallel(dim):
                            acc[d] = 0.0
                        for i in T.Parallel(1):
                            mx[i] = -T.infinity("float32")
                            sm[i] = 0.0

                    for t in T.serial(tiles):
                        for j in T.serial(key_tile):
                            # A tile past the end of the KV sequence reads the last row and
                            # is masked below, so the copy stays in bounds.
                            row = T.max(0, T.min(t * key_tile + j, seq_len_kv - 1))
                            T.copy(k[b, row, hkv, :], kt[j, :])
                            T.copy(v[b, row, hkv, :], vt[j, :])

                        with T.SimtVF(threads=64):
                            score = T.alloc_fragment((key_tile,), "float32")
                            mx_new = T.alloc_fragment((1,), "float32")
                            rescale = T.alloc_fragment((1,), "float32")
                            tsum = T.alloc_fragment((1,), "float32")
                            mred = T.alloc_reducer((1,), "float32", op="max")
                            sred = T.alloc_reducer((1,), "float32", op="sum")
                            for j in T.Parallel(key_tile):
                                score[j] = 0.0
                            for d in T.serial(dim):
                                for j in T.Parallel(key_tile):
                                    score[j] = score[j] + T.cast(qv[d], "float32") * T.cast(
                                        kt[j, d], "float32"
                                    )
                            for j in T.Parallel(key_tile):
                                kpos = t * key_tile + j
                                z = score[j] * scale
                                if softcap > 0:
                                    z = softcap * T.tanh(z / softcap)
                                score[j] = T.if_then_else(
                                    (kpos < seq_len_kv) & (kpos >= lo) & (kpos <= hi),
                                    z,
                                    -T.infinity("float32"),
                                )
                            T.reducer_init(mred)
                            for j in T.Parallel(key_tile):
                                T.reducer_update(mred[0], score[j])
                            T.finalize_reducer(mred, mx_new)
                            for i in T.Parallel(1):
                                mx_new[i] = T.max(mx_new[i], mx[i])
                                # A tile with no visible key leaves the running max at
                                # -inf; the neutral value keeps the rescale at 0 instead
                                # of exp(-inf - -inf), which is NaN and would poison the
                                # accumulator for every later tile.
                                mx_new[i] = T.if_then_else(
                                    mx_new[i] == -T.infinity("float32"), 0.0, mx_new[i]
                                )
                                rescale[i] = T.exp(mx[i] - mx_new[i])
                            for d in T.Parallel(dim):
                                acc[d] = acc[d] * rescale[0]
                            T.reducer_init(sred)
                            for j in T.Parallel(key_tile):
                                score[j] = T.exp(score[j] - mx_new[0])
                                T.reducer_update(sred[0], score[j])
                            T.finalize_reducer(sred, tsum)
                            for j in T.serial(key_tile):
                                for d in T.Parallel(dim):
                                    acc[d] = acc[d] + score[j] * T.cast(vt[j, d], "float32")
                            for i in T.Parallel(1):
                                sm[i] = sm[i] * rescale[i] + tsum[i]
                                mx[i] = mx_new[i]

                    with T.SimtVF(threads=64):
                        for d in T.Parallel(dim):
                            out[b, s, h, d] = T.cast(
                                T.if_then_else(sm[0] > 0, acc[d] / sm[0], 0.0), dtype
                            )
                        for i in T.Parallel(1):
                            # Natural log, as flash-attn returns it; a row that saw no key
                            # has an empty sum and reports -inf.
                            lse[b, h, s] = T.if_then_else(
                                sm[0] > 0,
                                mx[0] + T.log(sm[0]),
                                -T.infinity("float32"),
                            )

    return tilelang.compile(main, target="ascend")


class AscendGQADenseWithLSEKernel(Kernel, GQADenseFwdInterface):
    """Ascend dense GQA forward with log-sum-exp: one query head row per AI core."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: AttentionCall) -> Optional[str]:
        """The calls this implementation serves."""
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if call.dim <= 0 or call.dim % 16 != 0:
            return "requires a head dimension that is a positive multiple of 16"
        if call.heads_kv <= 0 or call.heads % call.heads_kv != 0:
            return "requires H_kv > 0 and H divisible by H_kv"
        if call.batch <= 0 or call.max_seqlen_q <= 0 or call.seqlen_kv <= 0:
            return "requires positive shapes"
        if call.is_fp8:
            return "does not serve FP8"
        if call.fuse_rope:
            return "does not serve fused RoPE"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall):
        scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
        args = (
            call.batch,
            call.max_seqlen_q,
            call.seqlen_kv,
            call.heads,
            call.heads_kv,
            call.dim,
            scale,
            call.softcap,
            call.window_size_left,
            call.window_size_right,
            call.is_causal,
        )
        device_index = call.device.index if call.device is not None else None
        return (args, call.dtype, device_index), lambda: cls(
            *args, dtype=call.dtype, device_index=device_index
        )

    def __init__(
        self,
        batch: int,
        seq_len_q: int,
        seq_len_kv: int,
        heads: int,
        heads_kv: int,
        dim: int,
        scale: float,
        softcap: float,
        window_size_left: int,
        window_size_right: int,
        is_causal: bool,
        dtype: torch.dtype = torch.bfloat16,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.scale = scale
        self.softcap = softcap
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.is_causal = is_causal
        self.dtype = dtype
        self._kernel = None
        # The Cube path tiles a square 128-key block and has no window or softcap
        # term; those calls keep the row-wise vector kernel.
        self._cube = (
            dim == 128
            and seq_len_kv % 128 == 0
            and not softcap
            and window_size_left < 0
            and window_size_right < 0
        )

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
        sinks: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if any(t is not None for t in (q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks)):
            raise ValueError(
                "AscendGQADenseWithLSEKernel serves neither FP8 scales, fused RoPE nor sinks"
            )
        self._require_devices(q=q, k=k, v=v)
        if self._cube:
            if self._kernel is None:
                group = self.heads // self.heads_kv
                span = 128 // group if 128 % group == 0 else 0
                use_pair = (
                    self.seq_len_kv % 256 == 0
                    and self.seq_len_kv >= self.seq_len_q
                    and span
                    and self.seq_len_q % span == 0
                )
                dtype = "float16" if self.dtype == torch.float16 else "bfloat16"
                if use_pair:
                    self._kernel = _make_cube_lse_pair_kernel(
                        self.batch,
                        self.seq_len_q,
                        self.seq_len_kv,
                        self.heads,
                        self.heads_kv,
                        self.dim,
                        dtype,
                        self.scale,
                        self.softcap,
                        self.is_causal,
                        pad_odd=self.seq_len_kv >= 1024,
                    )
                else:
                    self._kernel = _make_cube_lse_kernel(
                        self.batch,
                        self.seq_len_q,
                        self.seq_len_kv,
                        self.heads,
                        self.heads_kv,
                        self.dim,
                        dtype,
                        self.scale,
                        self.softcap,
                        self.is_causal,
                    )
            return self._kernel(q, k, v)
        if self._kernel is None:
            # One block per query-head row, capped at the physical core count so the
            # scheduler can overlap rows; the task loop covers the remainder.
            num_blocks = min(self.batch * self.seq_len_q * self.heads, 256)
            self._kernel = _make_gqa_lse_kernel(
                self.batch,
                self.seq_len_q,
                self.seq_len_kv,
                self.heads,
                self.heads_kv,
                self.dim,
                "float16" if self.dtype == torch.float16 else "bfloat16",
                self.scale,
                self.softcap,
                self.window_size_left,
                self.window_size_right,
                self.is_causal,
                num_blocks,
            )
        out = torch.empty(
            (self.batch, self.seq_len_q, self.heads, self.dim), device=q.device, dtype=q.dtype
        )
        lse = torch.empty(
            (self.batch, self.heads, self.seq_len_q), device=q.device, dtype=torch.float32
        )
        self._kernel(q, k, v, out, lse)
        return out, lse


register_kernel_type("GQADenseWithLSEFwdOp", "ascend", AscendGQADenseWithLSEKernel)

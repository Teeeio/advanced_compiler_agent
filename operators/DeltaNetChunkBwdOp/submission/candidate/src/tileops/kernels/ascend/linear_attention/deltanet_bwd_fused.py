"""Fused 64x64 DeltaNet backward (1 AIC : 2 AIV, zero GM intermediates).

Per (b,h) block walks chunks in reverse; S1/S2/S3 are fused inside one
T.MixedKernel. dS state, MD and B stay on chip; only inputs/outputs touch GM.
"""

import functools

import tilelang
import tilelang.ascend.language as T

from .deltanet_bwd import MAD_K
from .deltanet_bwd_dual import split_plan, _l2_streaming_hint


@functools.lru_cache(maxsize=32)
def _stage_fused_dual(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("fused dual only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    nc = length // chunk
    half = ck // 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        BETA: T.Tensor((batch, heads, length), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        AW: T.Tensor((batch, heads, length, chunk), dtype),
        AU: T.Tensor((batch, heads, length, chunk), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            v_ub = T.alloc_shared((half, bv), dtype)
            vn_ub = T.alloc_shared((half, bv), dtype)
            du_ub = T.alloc_shared((half, bv), dtype)
            sds_dt = T.alloc_shared((half, bv), dtype)
            beta_tmp = T.alloc_shared((half,), dtype)
            beta_col_dt = T.alloc_shared((ck,), dtype)
            cc_dt = T.alloc_shared((half, ck), dtype)
            cc_f32 = T.alloc_shared((half, ck), "float32")
            small = T.alloc_shared((half, ck), "float32")
            tk_f32 = T.alloc_shared((half, ck), "float32")
            da_f32 = T.alloc_shared((half, ck), "float32")
            dw_land_f32 = T.alloc_shared((half, ck), "float32")
            ds_state = T.alloc_shared((half, dim_v), "float32")
            md_state = T.alloc_shared((half, dim_v), "float32")
            b_state = T.alloc_shared((half, dim_v), "float32")
            s1_small = T.alloc_shared((half, ck), "float32")
            s1_pm_f32 = T.alloc_shared((half, ck), "float32")
            s1_qdo_f32 = T.alloc_shared((half, ck), "float32")
            s1_cc_dt = T.alloc_shared((half, ck), dtype)
            s12_dt = T.alloc_shared((half, dim_v), dtype)
            s2_ds_land = T.alloc_shared((half, ck), "float32")
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((ck, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            md_l1 = T.alloc_l1((ck, dim_v), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            s1_left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            s1_right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            s1_right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            s1_mtpm = T.alloc_l0c((ck, ck), "float32")
            s1_md = T.alloc_l0c((ck, dim_v), "float32")
            s1_qdo = T.alloc_l0c((dim_k, bv), "float32")
            s1_b = T.alloc_l0c((ck, bv), "float32")
            s2_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, sds_dt, beta_tmp,
                                beta_col_dt, cc_dt, cc_f32, small, tk_f32,
                                da_f32, dw_land_f32, ds_state, md_state, b_state,
                                s1_small, s1_pm_f32, s1_qdo_f32, s1_cc_dt,
                                s12_dt, s2_ds_land,
                                beta_col, dbeta_s, row_wide)})

            for bh_step in T.serial(T.ceildiv(batch * heads, blocks)):
                bh = bh_step * blocks + bx
                if bh < batch * heads:
                    request, head = bh // heads, bh % heads
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            T.simd.vsts(ds_state[i, 0], zero, m32)
                    for it in T.serial(nc):
                        ci = nc - 1 - it
                        row0 = ci * ck
                        gi = sid * half

                        # unified chunk loads
                        T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                        T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                        T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                        T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                        T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                        T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                        T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                        T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True, l2_cache_ctrl=_L2)
                        T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True, l2_cache_ctrl=_L2)
                        T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                        T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                        T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                        T.dual_copy(U[request, head, row0 : row0 + ck, :], vn_ub, l2_cache_ctrl=_L2)

                        # ---------------- S1 on-chip: Mt, MD, Pm, B ----------------
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(k_l1[0:ck, c0 : c0 + MAD_K], s1_left_l0[0:ck, 0:MAD_K])
                            T.copy(q_l1[0:ck, c0 : c0 + MAD_K], s1_right_t[0:ck, 0:MAD_K])
                            T.gemm(s1_left_l0[0:ck, 0:MAD_K], s1_right_t[0:ck, 0:MAD_K],
                                   s1_mtpm[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                        T.dual_copy(s1_mtpm[0:ck, 0:ck], s1_small)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            zero = T.simd.vdup(T.float32(0.0), "float32")
                            idx = T.simd.vci(0, "int32", "INC_ORDER")
                            for i in T.serial(half):
                                v = T.simd.vld(s1_small[i, 0])
                                cond = T.simd.vcmps(idx, gi + i, op="lt")
                                x = T.simd.vsel(zero, v, cond)
                                o = T.simd.vcvt(x, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(s1_cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(s1_cc_dt, mt_l1)
                        T.copy(mt_l1[0:ck, 0:ck], s1_left_l0[0:ck, 0:ck])
                        T.copy(do_l1[0:ck, 0:dim_v], s1_right_nt[0:ck, 0:dim_v])
                        T.gemm(s1_left_l0[0:ck, 0:ck], s1_right_nt[0:ck, 0:dim_v],
                               s1_md[0:ck, 0:dim_v], clear_accum=True)
                        T.dual_copy(s1_md[0:ck, 0:dim_v], md_state)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(md_state[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(s12_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(s12_dt, md_l1)
                        T.copy(wt_l1[0:dim_k, 0:ck], s1_left_l0[0:dim_k, 0:ck])
                        T.copy(k_l1[0:ck, 0:dim_k], s1_right_nt[0:ck, 0:dim_k])
                        T.gemm(s1_left_l0[0:dim_k, 0:ck], s1_right_nt[0:ck, 0:dim_k],
                               s1_mtpm[0:ck, 0:ck], clear_accum=True)
                        T.dual_copy(s1_mtpm[0:ck, 0:ck], s1_pm_f32)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(s1_pm_f32[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(s1_cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(s1_cc_dt, pm_l1)
                        T.copy(qt_l1[0:dim_k, 0:ck], s1_left_l0[0:dim_k, 0:ck])
                        T.copy(do_l1[0:ck, 0:bv], s1_right_nt[0:ck, 0:bv])
                        T.gemm(s1_left_l0[0:dim_k, 0:ck], s1_right_nt[0:ck, 0:bv],
                               s1_qdo[0:dim_k, 0:bv], clear_accum=True)
                        T.dual_copy(s1_qdo[0:dim_k, 0:bv], s1_qdo_f32)
                        T.copy(wt_l1[0:dim_k, 0:ck], s1_left_l0[0:dim_k, 0:ck])
                        T.copy(md_l1[0:ck, 0:dim_v], s1_right_nt[0:ck, 0:dim_v])
                        T.gemm(s1_left_l0[0:dim_k, 0:ck], s1_right_nt[0:ck, 0:dim_v],
                               s1_b[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(s1_b[0:ck, 0:bv], b_state)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                s = T.simd.vld(s1_qdo_f32[i, 0])
                                b = T.simd.vld(b_state[i, 0])
                                T.simd.vsts(b_state[i, 0], T.simd.vsub(s, b, m32), m32)

                        # ---------------- S2 recurrence on-chip: ds_old -> DS(dtype) -> ds_new ----------------
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(ds_state[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(s12_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(s12_dt, ds_col_l1)
                        T.copy(pm_l1[0:dim_k, 0:ck], s1_left_l0[0:dim_k, 0:ck])
                        T.copy(ds_col_l1[0:dim_k, 0:bv], s1_right_nt[0:dim_k, 0:bv])
                        T.gemm(s1_left_l0[0:dim_k, 0:ck], s1_right_nt[0:dim_k, 0:bv],
                               s2_ds[0:dim_k, 0:bv], clear_accum=True)
                        T.dual_copy(s2_ds[0:dim_k, 0:bv], s2_ds_land)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                d = T.simd.vld(ds_state[i, 0])
                                p = T.simd.vld(s2_ds_land[i, 0])
                                b = T.simd.vld(b_state[i, 0])
                                T.simd.vsts(ds_state[i, 0], T.simd.vadd(T.simd.vsub(d, p, m32), b, m32), m32)

                        # ---------------- S3 gradients (dvn = MD + K@dS_old) ----------------
                        T.dual_copy(S[request, head, ci, 0:dim_k, 0:bv], small, l2_cache_ctrl=_L2)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            one16 = T.simd.pset(16, "PAT_VL1")
                            one32 = T.simd.pset(32, "PAT_VL1")
                            zero32 = T.simd.vdup(T.float32(0.0), "float32")
                            packed = T.simd.vld(beta_col_dt[0])
                            ea = T.simd.vcvt(packed, "float32", part=0)
                            eb = T.simd.vcvt(packed, "float32", part=1)
                            ebv, _ = T.simd.vintlv(ea, eb)
                            T.simd.vsts(beta_col[0], ebv, m32)
                            for i in T.serial(half):
                                bt = T.simd.vld(beta_col_dt[gi + i], dist="BRC_B16")
                                T.simd.vsts(beta_tmp[i], bt, one16, dist="ONEPT_B16", extent=1)
                                T.simd.vsts(dbeta_s[i], zero32, one32, dist="ONEPT_B32", extent=1)
                                v = T.simd.vld(small[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(sds_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(sds_dt, sp_col_l1)
                        # G01 vn = u - w Sp (moved from S1; Sp already cast in sp_col_l1)
                        T.copy(w_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                        T.copy(sp_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(acc_v[0:ck, 0:bv], small)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                packed = T.simd.vld(vn_ub[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                uv, _ = T.simd.vintlv(a0, a1)
                                p = T.simd.vsub(uv, v, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(vn_ub[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.copy(k_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                        T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_cc[0:ck, 0:bv], clear_accum=True)
                        T.dual_copy(acc_cc[0:ck, 0:bv], tk_f32)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                md = T.simd.vld(md_state[i, 0])
                                g = T.simd.vld(tk_f32[i, 0])
                                p = T.simd.vadd(md, g, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(du_ub[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(vn_ub, vn_l1)
                        T.dual_copy(du_ub, du_l1)

                        for bv_i in range(n_bv):
                            j0 = bv_i * bv
                            # G02 dq += do Sp^T
                            T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                            T.copy(sp_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                                   acc_dq[0:ck, 0:dim_k], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G06/G06t
                            T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                            T.copy(vn_l1[0:ck, 0:bv], right_t[0:ck, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                                   acc_dm[0:ck, 0:ck], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G09 dk += vn dS^T
                            T.copy(vn_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                            T.copy(ds_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                                   acc_dk[0:ck, 0:dim_k], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G11 dw += du Sp^T
                            T.copy(du_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                            T.copy(sp_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                                   acc_dw[0:ck, 0:dim_k], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G16 dAinv += du v^T
                            T.copy(du_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                            T.copy(v_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                                   acc_cc[0:ck, 0:ck], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G14 tv = Au^T du
                            T.copy(aut_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                            T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                                   acc_v[0:ck, 0:bv], clear_accum=True)
                            T.dual_copy(acc_v[0:ck, 0:bv], small)
                            with T.SimdVF():
                                m32 = T.simd.pset(32)
                                m16 = T.simd.pset(16, "PAT_VL64")
                                for i in T.serial(half):
                                    v = T.simd.vld(small[i, 0])
                                    bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                    p = T.simd.vmul(v, bb, m32)
                                    o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                    aa, _ = T.simd.vdintlv(o, o)
                                    T.simd.vsts(vn_ub[i, 0], aa, m16, dist="NORM_B16", extent=64)
                            T.dual_copy(vn_ub, DVO[request, head, row0 : row0 + ck, j0 : j0 + bv])
                            with T.SimdVF():
                                m32 = T.simd.pset(32)
                                for i in T.serial(half):
                                    v = T.simd.vld(small[i, 0])
                                    packed = T.simd.vld(v_ub[i, 0])
                                    a0 = T.simd.vcvt(packed, "float32", part=0)
                                    a1 = T.simd.vcvt(packed, "float32", part=1)
                                    vv, _ = T.simd.vintlv(a0, a1)
                                    T.simd.vsts(small[i, 0], T.simd.vmul(v, vv, m32), m32)
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                rv32 = T.simd.pset(32, "PAT_VL32")
                                rv16 = T.simd.pset(32, "PAT_VL16")
                                rv8 = T.simd.pset(32, "PAT_VL8")
                                rv4 = T.simd.pset(32, "PAT_VL4")
                                rv2 = T.simd.pset(32, "PAT_VL2")
                                for i in T.serial(half):
                                    v = T.simd.vld(small[i, 0])
                                    s1 = T.simd.vcadd(v, full)
                                    s2 = T.simd.vcadd(s1, rv32)
                                    s3 = T.simd.vcadd(s2, rv16)
                                    s4 = T.simd.vcadd(s3, rv8)
                                    s5 = T.simd.vcadd(s4, rv4)
                                    s6 = T.simd.vcadd(s5, rv2)
                                    old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                    T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full), one,
                                                dist="ONEPT_B32", extent=1)

                        # dw and dqk: one landing burst, two L1 outputs
                        T.dual_copy(acc_dw[0:ck, 0:dim_k], dw_land_f32)
                        T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(dw_land_f32[i, 0])
                                p = T.simd.vmuls(v, T.float32(-1.0), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, dw_l1)

                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            zero = T.simd.vdup(T.float32(0.0), "float32")
                            idx = T.simd.vci(0, "int32", "INC_ORDER")
                            for i in T.serial(half):
                                v = T.simd.vld(cc_f32[i, 0])
                                cond = T.simd.vcmps(idx, gi + i, op="le")
                                x = T.simd.vsel(v, zero, cond)
                                o = T.simd.vcvt(x, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(sds_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(sds_dt, dqk_l1)

                        # G07 dq += dqk k ; G08 dk += dqk^T q ; G13 dk += beta*tk
                        T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dq[0:ck, 0:dim_k], clear_accum=False)
                        T.copy(dqk_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                        T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dk[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)

                        # G13b tk = Aw^T dw -> acc_v (acc_dq still holds dq).
                        T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_v[0:ck, 0:bv], clear_accum=True)

                        # G15 dAinv = dw k^T  (acc_cc already holds G16's du v^T)
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(dw_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                            T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                            T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                                   acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=False)

                        # One landing burst: dq, tk, dAinv (was three hand-offs).
                        T.dual_copy(acc_dq[0:ck, 0:dim_k], cc_f32)
                        T.dual_copy(acc_v[0:ck, 0:bv], tk_f32)
                        T.dual_copy(acc_cc[0:ck, 0:ck], da_f32)
                        T.dual_copy(K[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(cc_f32[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, DQ[request, head, row0 : row0 + ck, :])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half):
                                tk = T.simd.vld(tk_f32[i, 0])
                                packed = T.simd.vld(v_ub[i, 0])
                                a0 = T.simd.vcvt(packed, "float32", part=0)
                                a1 = T.simd.vcvt(packed, "float32", part=1)
                                kv, _ = T.simd.vintlv(a0, a1)
                                T.simd.vsts(small[i, 0], T.simd.vmul(tk, kv, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full), one,
                                            dist="ONEPT_B32", extent=1)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            beta_vec = T.simd.vld(beta_col[0])
                            for i in T.serial(half):
                                v = T.simd.vld(da_f32[i, 0])
                                p = T.simd.vmul(v, beta_vec, m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, da_l1)

                        # G17 X = Aw^T dAinv ; G18 dP = X Aw^T
                        T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(da_l1[0:ck, 0:ck], right_nt[0:ck, 0:ck])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:ck],
                               acc_cc[0:ck, 0:ck], clear_accum=True)
                        T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                v = T.simd.vld(cc_f32[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, dp1_l1)
                        T.copy(dp1_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(aw_l1[0:ck, 0:ck], right_t[0:ck, 0:ck])
                        T.gemm(left_l0[0:ck, 0:ck], right_t[0:ck, 0:ck],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                        T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            zero = T.simd.vdup(T.float32(0.0), "float32")
                            idx = T.simd.vci(0, "int32", "INC_ORDER")
                            for i in T.serial(half):
                                v = T.simd.vld(cc_f32[i, 0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                                cond = T.simd.vcmps(idx, gi + i, op="lt")
                                x = T.simd.vsel(p, zero, cond)
                                o = T.simd.vcvt(x, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, dg_l1)

                        # G19 kk = k k^T (into acc_cc; dP stays in cc_f32)
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                            T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                            T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                                   acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))

                        # G20/G21 dk += dG k + dG^T k (independent of the kk landing)
                        T.copy(dg_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dk[0:ck, 0:dim_k], clear_accum=False)
                        T.copy(dg_l1[0:ck, 0:ck], left_t[0:ck, 0:ck])
                        T.gemm(left_t[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dk[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)

                        # One landing burst for kk and dk.
                        T.dual_copy(acc_cc[0:ck, 0:ck], small)
                        T.dual_copy(acc_dk[0:ck, 0:dim_k], da_f32)
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0.0), "float32")
                            idx = T.simd.vci(0, "int32", "INC_ORDER")
                            for i in T.serial(half):
                                dp = T.simd.vld(cc_f32[i, 0])
                                cond = T.simd.vcmps(idx, gi + i, op="lt")
                                sel = T.simd.vsel(dp, zero, cond)
                                neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                                v = T.simd.vld(small[i, 0])
                                T.simd.vsts(small[i, 0], T.simd.vmul(v, neg, m32), m32)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            rv32 = T.simd.pset(32, "PAT_VL32")
                            rv16 = T.simd.pset(32, "PAT_VL16")
                            rv8 = T.simd.pset(32, "PAT_VL8")
                            rv4 = T.simd.pset(32, "PAT_VL4")
                            rv2 = T.simd.pset(32, "PAT_VL2")
                            for i in T.serial(half):
                                v = T.simd.vld(small[i, 0])
                                s1 = T.simd.vcadd(v, full)
                                s2 = T.simd.vcadd(s1, rv32)
                                s3 = T.simd.vcadd(s2, rv16)
                                s4 = T.simd.vcadd(s3, rv8)
                                s5 = T.simd.vcadd(s4, rv4)
                                s6 = T.simd.vcadd(s5, rv2)
                                old = T.simd.vld(dbeta_s[i], dist="BRC_B32")
                                T.simd.vsts(dbeta_s[i], T.simd.vadd(old, s6, full), one,
                                            dist="ONEPT_B32", extent=1)

                        # dk -> GM ; dbeta -> GM
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half):
                                dk = T.simd.vld(da_f32[i, 0])
                                tk = T.simd.vld(tk_f32[i, 0])
                                bb = T.simd.vld(beta_col[gi + i], dist="BRC_B32")
                                p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                                o = T.simd.vcvt(p, dtype, part=0, sat=False)
                                aa, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(cc_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(cc_dt, DKO[request, head, row0 : row0 + ck, :])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            m16 = T.simd.pset(16, "PAT_VL32")
                            v = T.simd.vld(dbeta_s[0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(beta_tmp[0], aa, m16, dist="NORM_B16", extent=32)
                        T.copy(beta_tmp, DBETA[request, head, row0 + gi : row0 + gi + half])
    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

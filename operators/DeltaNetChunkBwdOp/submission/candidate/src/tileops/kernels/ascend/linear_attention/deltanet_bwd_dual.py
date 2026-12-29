"""Dual-AIV 64 x 64 stage kernels (M-split across the two AIVs via T.dual_copy).

The 128 x 128 path lives in ``deltanet_bwd_wide.py``; keeping it separate leaves these
64 kernels byte-for-byte unchanged.
"""

import functools

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

from .deltanet_bwd import MAD_K


def _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk):
    """Mode-5 hint for single-consumer GM reads, gated by the working set.

    The five intermediates dominate: at >=96 MiB the streams exceed L2 and
    "notalloc_clean" stops them from evicting each other; below that the
    default policy is kept so small shapes are byte-identical.
    """
    nc = length // chunk
    esz = 2  # float16 / bfloat16
    inputs = 6 * batch * heads * length * max(dim_k, dim_v) * esz
    state = batch * heads * (nc + 1) * dim_k * dim_v * 4
    per_chunk = (chunk * dim_v * esz + chunk * chunk * esz
                 + dim_k * dim_v * 4 + dim_k * dim_v * 4 + chunk * dim_v * esz)
    interm = batch * heads * nc * per_chunk
    return "notalloc_clean" if inputs + state + interm > 96 * 1024 * 1024 else 0
from .deltanet_bwd_split import split_plan

__all__ = ["_stage2_dual"]


@functools.lru_cache(maxsize=32)
def _stage2_dual(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small)})

            with T.SimtVF(threads=threads):
                for i, j in T.Parallel(half_k, dim_v):
                    ds[i, j] = T.float32(0.0)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                T.copy(MT[request, head, ci, :, :], mt_l1, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[request, head, ci, :, :])
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(half_k, bv):
                        ds_dt[i, j] = T.cast(ds[i, j], dtype)
                T.dual_copy(ds_dt, ds_col_l1)

                T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                       acc_v[0:ck, 0:bv], clear_accum=True)
                for mad in range(dk_mad):
                    c0 = mad * MAD_K
                    T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                    T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                    T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=False)
                T.dual_copy(acc_v[0:ck, 0:bv], small)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(half_c, bv):
                        du_ub[i, j] = T.cast(small[i, j], dtype)
                T.dual_copy(du_ub, DVN[request, head, ci, :, :])
                T.dual_copy(du_ub, du_l1)

                T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(half_k, bv):
                        ds[i, j] = ds[i, j] - ds_land[i, j]
                T.dual_copy(QDO[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(half_k, bv):
                        ds[i, j] = ds[i, j] + ds_land[i, j]

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


# --------------------------------------------------------------------------- #
# Stage 3: dual-AIV, L0C -> UB direct, no XG GM staging                      #
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _stage3_dual(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 3 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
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
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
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
            ct_m = T.alloc_shared((half, ck), dtype)
            ct_n = T.alloc_shared((ck, half), dtype)
            aw_col = T.alloc_shared((ck, half), dtype)
            cc_f32 = T.alloc_shared((half, ck), "float32")
            small = T.alloc_shared((half, ck), "float32")
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            dgt_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((ck, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            awtb_l1 = T.alloc_l1((ck, ck), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_dmt = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, sds_dt, beta_tmp,
                                beta_col_dt, cc_dt, ct_m, ct_n, aw_col, cc_f32, small,
                                beta_col, dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(VN[request, head, ci, :, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DVN[request, head, ci, :, :], du_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DS[request, head, ci, :, :], cc_f32, l2_cache_ctrl=_L2)
                    T.dual_copy(S[request, head, ci, 0:dim_k, 0:bv], small, l2_cache_ctrl=_L2)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(ck):
                            beta_col[i] = T.cast(beta_col_dt[i], "float32")
                        for i in T.Parallel(half):
                            beta_tmp[i] = beta_col_dt[gi + i]
                            dbeta_s[i] = T.float32(0.0)
                        for i, j in T.Parallel(half, bv):
                            sds_dt[i, j] = T.cast(small[i, j], dtype)
                    T.dual_copy(sds_dt, sp_col_l1)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, bv):
                            sds_dt[i, j] = T.cast(cc_f32[i, j], dtype)
                    T.dual_copy(sds_dt, ds_col_l1)
                    T.dual_copy(vn_ub, vn_l1)
                    T.dual_copy(du_ub, du_l1)

                    # diag(beta) * Aw^T, for `dk += beta * tk`.
                    # awtb rows are the AIV's half, so the AW half must be *columns*
                    # (an N-split load); transposing it into a (half, ck) tile makes the
                    # L1 write an M-split.
                    T.dual_copy(AW[request, head, row0 : row0 + ck, :], aw_col, l2_cache_ctrl=_L2)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            ct_m[i, j] = T.cast(
                                beta_col[gi + i] * T.cast(aw_col[j, i], "float32"), dtype)
                    T.dual_copy(ct_m, awtb_l1)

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
                        T.copy(vn_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                        T.copy(do_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_dmt[0:ck, 0:ck], transpose_B=True,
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
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(half, bv):
                                vn_ub[i, j] = T.cast(beta_col[gi + i] * small[i, j], dtype)
                        T.dual_copy(vn_ub, DVO[request, head, row0 : row0 + ck, j0 : j0 + bv])
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(half, bv):
                                small[i, j] = small[i, j] * T.cast(v_ub[i, j], "float32")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(half):
                                av = T.alloc_local((1,), "float32")
                                av[0] = T.float32(0.0)
                                for j in T.serial(bv):
                                    av[0] = av[0] + small[i, j]
                                row_wide[i] = av[0]
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(half):
                                dbeta_s[i] = dbeta_s[i] + row_wide[i]

                    # dw = -G11 -> L1
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(T.float32(-1.0) * small[i, j], dtype)
                    T.dual_copy(cc_dt, dw_l1)

                    # dqk = tril(dM) ; dqk^T = triu(dM^T)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j <= gi + i, cc_f32[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, dqk_l1)
                    T.dual_copy(acc_dmt[0:ck, 0:ck], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= gi + i, cc_f32[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, mt_l1)

                    # G07 dq += dqk k ; G08 dk += dqk^T q ; G13 dk += beta*tk
                    T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(awtb_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)

                    # dq -> GM
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j], dtype)
                    T.dual_copy(cc_dt, DQ[request, head, row0 : row0 + ck, :])

                    # G13b tk = Aw^T dw ; dbeta += rowsum(tk * k)
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=True)
                    T.dual_copy(acc_dq[0:ck, 0:dim_k], cc_f32)
                    T.dual_copy(K[request, head, row0 : row0 + ck, :], cc_dt, l2_cache_ctrl=_L2)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            small[i, j] = cc_f32[i, j] * T.cast(cc_dt[i, j], "float32")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(half):
                            av = T.alloc_local((1,), "float32")
                            av[0] = T.float32(0.0)
                            for j in T.serial(ck):
                                av[0] = av[0] + small[i, j]
                            row_wide[i] = av[0]
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(half):
                            dbeta_s[i] = dbeta_s[i] + row_wide[i]

                    # G15 dAinv = dw k^T  (acc_cc already holds G16)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(dw_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j] * beta_col[j], dtype)
                    T.dual_copy(cc_dt, da_l1)

                    # G17 X = Aw^T dAinv ; G18 dP = X Aw^T
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(da_l1[0:ck, 0:ck], right_nt[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j], dtype)
                    T.dual_copy(cc_dt, dp1_l1)
                    T.copy(dp1_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(aw_l1[0:ck, 0:ck], right_t[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_t[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j < gi + i,
                                               T.float32(-1.0) * cc_f32[i, j] * beta_col[gi + i],
                                               T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, dg_l1)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            ct_n[j, i] = cc_dt[i, j]
                    T.dual_copy(ct_n, dgt_l1)

                    # G19 kk = k k^T ; dbeta += rowsum(-strict_tril(dP) * kk)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            small[i, j] = small[i, j] * T.if_then_else(
                                j < gi + i, T.float32(-1.0) * cc_f32[i, j], T.float32(0.0))
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(half):
                            av = T.alloc_local((1,), "float32")
                            av[0] = T.float32(0.0)
                            for j in T.serial(ck):
                                av[0] = av[0] + small[i, j]
                            row_wide[i] = av[0]
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(half):
                            dbeta_s[i] = dbeta_s[i] + row_wide[i]

                    # G20/G21 dk += dG k + dG^T k
                    T.copy(dg_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dgt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)

                    # dk -> GM ; dbeta -> GM
                    T.dual_copy(acc_dk[0:ck, 0:dim_k], cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j], dtype)
                    T.dual_copy(cc_dt, DKO[request, head, row0 : row0 + ck, :])
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(half):
                            beta_tmp[i] = T.cast(dbeta_s[i], dtype)
                    T.copy(beta_tmp, DBETA[request, head, row0 + gi : row0 + gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage1_dual(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            vn_ub = T.alloc_shared((half, bv), dtype)
            s_dt = T.alloc_shared((half, bv), dtype)
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (vn_ub, s_dt, s_land, small, cc_dt)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(U[request, head, row0 : row0 + ck, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(S[request, head, ci, 0:dim_k, 0:bv], s_land, l2_cache_ctrl=_L2)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, bv):
                            s_dt[i, j] = T.cast(s_land[i, j], dtype)
                    T.dual_copy(s_dt, sp_col_l1)

                    # G01 vn = u - w Sp
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(w_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(sp_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, bv):
                            vn_ub[i, j] = T.cast(
                                T.cast(vn_ub[i, j], "float32") - small[i, j], dtype)
                    T.dual_copy(vn_ub, VN[request, head, ci, :, :])

                    # G04 Mt = triu(k q^T)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= gi + i, small[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, MT[request, head, ci, :, :])

                    # G03 qdo = q^T do
                    T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], s_land)
                    T.dual_copy(s_land, QDO[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



@functools.lru_cache(maxsize=32)
def _stage1_dual_vn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (s_land, small, cc_dt)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)

                    # G04 Mt = triu(k q^T)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= gi + i, small[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, MT[request, head, ci, :, :])

                    # G03 qdo = q^T do
                    T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], s_land)
                    T.dual_copy(s_land, QDO[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

@functools.lru_cache(maxsize=32)
def _stage3_dual_b3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 3 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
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
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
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
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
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
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((ck, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, sds_dt, beta_tmp,
                                beta_col_dt, cc_dt, cc_f32, small, tk_f32,
                                da_f32, beta_col, dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(VN[request, head, ci, :, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DVN[request, head, ci, :, :], du_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DS[request, head, ci, :, :], cc_f32, l2_cache_ctrl=_L2)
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
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(sds_dt, ds_col_l1)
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
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], small)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small[i, 0])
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



@functools.lru_cache(maxsize=32)
def _stage3_dual_b3_vn3_b2_dvn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """64x64 S3 horizontally batched by 2 (no T.Stage; shared row/col UB landings).

    Each block owns pairs of independent work items (c0, c1): same-stage GEMM pairs
    land into the two slots of one UB buffer and are consumed by one SimdVF region,
    slot 0 fully first and slot 1 second (32-vreg safety).
    """
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual S3 b2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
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
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        DQ: T.Tensor((batch * heads * nc, ck, dim_k), dtype),
        DKO: T.Tensor((batch * heads * nc, ck, dim_k), dtype),
        DVO: T.Tensor((batch * heads * nc, ck, dim_v), dtype),
        DBETA: T.Tensor((batch * heads * nc, ck), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # --- UB row-layout landings (2 slots, contiguous 256 B rows) ---
            small_c = T.alloc_shared((2, half, ck), "float32")
            cc_f32_c = T.alloc_shared((2, half, ck), "float32")
            tk_f32_c = T.alloc_shared((2, half, ck), "float32")
            da_f32_c = T.alloc_shared((2, half, ck), "float32")
            dw_land_c = T.alloc_shared((2, half, ck), "float32")
            dq_land_c = T.alloc_shared((2, half, ck), "float32")
            # --- UB column-layout dtype/fp32 staging buffers ---
            sds_dt_c = T.alloc_shared((half, 4 * ck), dtype)
            vn_du_c = T.alloc_shared((half, 4 * ck), dtype)
            out_c = T.alloc_shared((half, 2 * bv), dtype)
            beta_col_dt_0 = T.alloc_shared((ck,), dtype)
            beta_col_dt_1 = T.alloc_shared((ck,), dtype)
            beta_col_0 = T.alloc_shared((ck,), "float32")
            beta_col_1 = T.alloc_shared((ck,), "float32")
            beta_out_c = T.alloc_shared((2, half), dtype)
            dbeta_s_0 = T.alloc_shared((half,), "float32")
            dbeta_s_1 = T.alloc_shared((half,), "float32")
            # --- per-lane L1 inputs ---
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            v_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1_0 = T.alloc_l1((ck, ck), dtype)
            aw_l1_1 = T.alloc_l1((ck, ck), dtype)
            awt_l1_0 = T.alloc_l1((ck, ck), dtype)
            awt_l1_1 = T.alloc_l1((ck, ck), dtype)
            aut_l1_0 = T.alloc_l1((ck, ck), dtype)
            aut_l1_1 = T.alloc_l1((ck, ck), dtype)
            w_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            w_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            # --- combined L1 buffers: columns are [slot0 | slot1] (or 4 blocks) ---
            sd_l1 = T.alloc_l1((dim_k, 4 * bv), dtype)
            vn_du_l1 = T.alloc_l1((ck, 4 * bv), dtype)
            dwdqk_l1 = T.alloc_l1((ck, 4 * ck), dtype)
            da_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            dp1_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            dg_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            # --- L0A/L0B per lane ---
            left_l0_0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t_0 = T.alloc_l0a((ck, ck), dtype)
            left_t_1 = T.alloc_l0a((ck, ck), dtype)
            right_nt_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_nt_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            # --- L0C per lane ---
            acc_dq_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dq_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm_0 = T.alloc_l0c((ck, ck), "float32")
            acc_dm_1 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_0 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_1 = T.alloc_l0c((ck, ck), "float32")
            acc_v_0 = T.alloc_l0c((ck, bv), "float32")
            acc_v_1 = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, cc_f32_c, tk_f32_c, da_f32_c, dw_land_c, dq_land_c,
                                sds_dt_c, vn_du_c, out_c,
                                beta_col_dt_0, beta_col_dt_1, beta_col_0, beta_col_1,
                                beta_out_c, dbeta_s_0, dbeta_s_1)})

            for pstep in T.Pipelined(T.ceildiv(n_pairs, blocks), num_stages=2):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    valid1 = (pair * 2 + 1) < total_works
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half

                    # ---------------- prologue: loads both lanes ----------------
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)
                    T.copy(V[req0, head0, row0_0:row0_0 + ck, :], v_l1_0, l2_cache_ctrl=_L2)
                    T.copy(V[req1, head1, row0_1:row0_1 + ck, :], v_l1_1, l2_cache_ctrl=_L2)
                    T.copy(W[req0, head0, row0_0:row0_0 + ck, :], w_l1_0, l2_cache_ctrl=_L2)
                    T.copy(W[req1, head1, row0_1:row0_1 + ck, :], w_l1_1, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], awt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], awt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req0, head0, row0_0:row0_0 + ck, :], aut_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req1, head1, row0_1:row0_1 + ck, :], aut_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], aw_l1_0, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], aw_l1_1, l2_cache_ctrl=_L2)
                    T.copy(BETA[req0, head0, row0_0:row0_0 + ck], beta_col_dt_0, l2_cache_ctrl=_L2)
                    T.copy(BETA[req1, head1, row0_1:row0_1 + ck], beta_col_dt_1, l2_cache_ctrl=_L2)
                    T.dual_copy(U[req0, head0, row0_0:row0_0 + ck, :], vn_du_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(U[req1, head1, row0_1:row0_1 + ck, :], vn_du_c[0:half, ck:2 * ck], l2_cache_ctrl=_L2)
                    T.dual_copy(S[req0, head0, ci0, 0:dim_k, 0:bv], small_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(S[req1, head1, ci1, 0:dim_k, 0:bv], small_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(DS[req0, head0, ci0, :, :], cc_f32_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(DS[req1, head1, ci1, :, :], cc_f32_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)

                    # beta init + Sp/DS cast, slot0 then slot1 (no interleaving)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_0[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_0[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_0[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_out_c[0, i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_0[i], zero32, one32, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 2 * ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_1[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_1[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_1[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_out_c[1, i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_1[i], zero32, one32, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 3 * ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(sds_dt_c, sd_l1)
                    T.dual_copy(V[req0, head0, row0_0:row0_0 + ck, :], sds_dt_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(V[req1, head1, row0_1:row0_1 + ck, :], sds_dt_c[0:half, bv:2 * bv], l2_cache_ctrl=_L2)

                    T.dual_copy(MD[req0, head0, ci0, :, :], cc_f32_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(MD[req1, head1, ci1, :, :], cc_f32_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    # G01 pair: vn = u - w Sp  (sp slices 0 and ck)
                    T.copy(w_l1_0[0:ck, 0:dim_k], left_l0_0[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_nt_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:dim_k], right_nt_0[0:dim_k, 0:bv],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(w_l1_1[0:ck, 0:dim_k], left_l0_1[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_nt_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:dim_k], right_nt_1[0:dim_k, 0:bv],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_v_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                    # G_dvn = K @ DS pair, land in tk_f32_c slots
                    T.copy(k_l1_0[0:ck, 0:dim_k], left_l0_0[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, 2 * ck:3 * ck], right_nt_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:dim_k], right_nt_0[0:dim_k, 0:bv],
                           acc_cc_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(k_l1_1[0:ck, 0:dim_k], left_l0_1[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, 3 * ck:4 * ck], right_nt_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:dim_k], right_nt_1[0:dim_k, 0:bv],
                           acc_cc_1[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:bv], tk_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:bv], tk_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            packed = T.simd.vld(vn_du_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            uv, _ = T.simd.vintlv(a0, a1)
                            p = T.simd.vsub(uv, v, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            packed = T.simd.vld(vn_du_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            uv, _ = T.simd.vintlv(a0, a1)
                            p = T.simd.vsub(uv, v, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            md = T.simd.vld(cc_f32_c[0, i, 0])
                            g = T.simd.vld(tk_f32_c[0, i, 0])
                            p = T.simd.vadd(md, g, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 2 * ck], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            md = T.simd.vld(cc_f32_c[1, i, 0])
                            g = T.simd.vld(tk_f32_c[1, i, 0])
                            p = T.simd.vadd(md, g, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 3 * ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(vn_du_c, vn_du_l1)

                    # ---------------- main 6-GEMM stage, paired ----------------
                    T.copy(do_l1_0[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dq_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_1[0:ck, 0:bv], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dq_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_0[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(vn_du_l1[0:ck, 0:bv], right_t_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv],
                           acc_dm_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_1[0:ck, 0:bv], left_l0_1[0:ck, 0:bv])
                    T.copy(vn_du_l1[0:ck, ck:2 * ck], right_t_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv],
                           acc_dm_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 2 * ck:3 * ck], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dk_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 3 * ck:4 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dk_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dw_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dw_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:bv])
                    T.copy(v_l1_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(v_l1_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(aut_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], right_nt_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:bv],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(aut_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], right_nt_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:bv],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    # ---------------- dw / dqk landing and VF -> combined L1 ----------------
                    T.dual_copy(acc_dw_0[0:ck, 0:dim_k], dw_land_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dw_1[0:ck, 0:dim_k], dw_land_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_dm_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dm_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(dw_land_c[0, i, 0])
                            p = T.simd.vmuls(v, T.float32(-1.0), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(dw_land_c[1, i, 0])
                            p = T.simd.vmuls(v, T.float32(-1.0), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 2 * ck], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 3 * ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(vn_du_c, dwdqk_l1)
                    T.dual_copy(acc_v_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vmul(v, bb, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vmul(v, bb, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            vv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, vv, m32), m32)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            vv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, vv, m32), m32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(out_c[0:half, s * bv:s * bv + bv], DVO[pair * 2 + s, 0:ck, 0:bv])


                    # ---------------- G07/G08/G13b/G15 paired ----------------
                    T.copy(dwdqk_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dq_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dq_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 2 * ck:3 * ck], left_t_0[0:ck, 0:ck])
                    T.copy(q_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 3 * ck:4 * ck], left_t_1[0:ck, 0:ck])
                    T.copy(q_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(dwdqk_l1[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(dwdqk_l1[0:ck, ck:2 * ck], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    T.copy(dwdqk_l1[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=False)

                    # ---------------- grouped landing: dq, tk, dAinv ----------------
                    T.dual_copy(acc_dq_0[0:ck, 0:dim_k], dq_land_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dq_1[0:ck, 0:dim_k], dq_land_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_v_0[0:ck, 0:bv], tk_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], tk_f32_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], da_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], da_f32_c[1, 0:half, 0:ck])
                    T.dual_copy(K[req0, head0, row0_0:row0_0 + ck, :], sds_dt_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(K[req1, head1, row0_1:row0_1 + ck, :], sds_dt_c[0:half, bv:2 * bv], l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        beta_vec = T.simd.vld(beta_col_0[0])
                        for i in T.serial(half):
                            v = T.simd.vld(da_f32_c[0, i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        beta_vec = T.simd.vld(beta_col_1[0])
                        for i in T.serial(half):
                            v = T.simd.vld(da_f32_c[1, i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, da_l1_c)
                    # ---------------- G17 X = Aw^T dAinv, paired ----------------
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(da_l1_c[0:ck, 0:ck], right_nt_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(da_l1_c[0:ck, ck:2 * ck], right_nt_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, dp1_l1_c)

                    # ---------------- G18 dP = X Aw^T, paired ----------------
                    T.copy(dp1_l1_c[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(aw_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(dp1_l1_c[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(aw_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, dg_l1_c)


                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(dq_land_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(dq_land_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(out_c[0:half, s * ck:s * ck + ck], DQ[pair * 2 + s, 0:ck, 0:dim_k])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half):
                            tk = T.simd.vld(tk_f32_c[0, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            kv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(dw_land_c[0, i, 0], T.simd.vmul(tk, kv, m32), m32)
                        for i in T.serial(half):
                            tk = T.simd.vld(tk_f32_c[1, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            kv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(dw_land_c[1, i, 0], T.simd.vmul(tk, kv, m32), m32)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(dw_land_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(dw_land_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)

                    # ---------------- G19/G20/G21 paired ----------------
                    T.copy(k_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(k_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(dg_l1_c[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1_c[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1_c[0:ck, 0:ck], left_t_0[0:ck, 0:ck])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(dg_l1_c[0:ck, ck:2 * ck], left_t_1[0:ck, 0:ck])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)

                    # ---------------- kk / dk landing, dbeta, stores ----------------
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_dk_0[0:ck, 0:dim_k], da_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dk_1[0:ck, 0:dim_k], da_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small_c[0, i, 0])
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, neg, m32), m32)
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small_c[1, i, 0])
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, neg, m32), m32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            dk = T.simd.vld(da_f32_c[0, i, 0])
                            tk = T.simd.vld(tk_f32_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            dk = T.simd.vld(da_f32_c[1, i, 0])
                            tk = T.simd.vld(tk_f32_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        v = T.simd.vld(dbeta_s_0[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_out_c[0, 0], aa, m16v, dist="NORM_B16", extent=32)
                        v = T.simd.vld(dbeta_s_1[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_out_c[1, 0], aa, m16v, dist="NORM_B16", extent=32)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(out_c[0:half, s * ck:s * ck + ck], DKO[pair * 2 + s, 0:ck, 0:dim_k])
                            T.copy(beta_out_c[s, 0:half], DBETA[pair * 2 + s, gi:gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

@functools.lru_cache(maxsize=32)
def _stage3_dual_b3_vn3_dvn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 3 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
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
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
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
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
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
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, sds_dt, beta_tmp,
                                beta_col_dt, cc_dt, cc_f32, small, tk_f32,
                                da_f32, beta_col, dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(U[request, head, row0 : row0 + ck, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DS[request, head, ci, :, :], cc_f32, l2_cache_ctrl=_L2)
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
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(sds_dt, ds_col_l1)
                    T.dual_copy(MD[request, head, ci, :, :], cc_f32, l2_cache_ctrl=_L2)
                    T.copy(k_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                    T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                    T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_cc[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:bv], tk_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            md = T.simd.vld(cc_f32[i, 0])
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
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], small)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small[i, 0])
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



@functools.lru_cache(maxsize=32)
def _stage3_dual_b3_vn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 3 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    n_k = dim_k // ck
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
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
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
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
            beta_col = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((half,), "float32")
            row_wide = T.alloc_shared((half,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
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
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t = T.alloc_l0a((ck, ck), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, sds_dt, beta_tmp,
                                beta_col_dt, cc_dt, cc_f32, small, tk_f32,
                                da_f32, beta_col, dbeta_s, row_wide)})

            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1, l2_cache_ctrl=_L2)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_col_dt, l2_cache_ctrl=_L2)
                    T.dual_copy(V[request, head, row0 : row0 + ck, :], v_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(U[request, head, row0 : row0 + ck, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DVN[request, head, ci, :, :], du_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(DS[request, head, ci, :, :], cc_f32, l2_cache_ctrl=_L2)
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
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(sds_dt, ds_col_l1)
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
                    T.dual_copy(acc_dw[0:ck, 0:dim_k], small)
                    T.dual_copy(acc_dm[0:ck, 0:ck], cc_f32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small[i, 0])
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

@functools.lru_cache(maxsize=32)
def _stage2_dual_simd(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual Stage 2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)
    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    T.simd.vsts(ds[i, 0], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                T.copy(MT[request, head, ci, :, :], mt_l1, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[request, head, ci, :, :])
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(ds_dt, ds_col_l1)

                T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                       acc_v[0:ck, 0:bv], clear_accum=True)
                for mad in range(dk_mad):
                    c0 = mad * MAD_K
                    T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                    T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                    T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=False)
                T.dual_copy(acc_v[0:ck, 0:bv], small)
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_c):
                        v = T.simd.vld(small[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(du_ub, DVN[request, head, ci, :, :])
                T.dual_copy(du_ub, du_l1)

                T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                T.dual_copy(QDO[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vadd(v, s, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage1_dual_pb(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB Stage 1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            vn_ub = T.alloc_shared((half, bv), dtype)
            s_dt = T.alloc_shared((half, bv), dtype)
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            md_f32 = T.alloc_shared((half, dim_v), "float32")
            md_dt = T.alloc_shared((half, dim_v), dtype)
            pm_f32 = T.alloc_shared((half, ck), "float32")
            pm_dt = T.alloc_shared((half, ck), dtype)
            b_f32 = T.alloc_shared((half, dim_v), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            md_l1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (vn_ub, s_dt, s_land, small, cc_dt,
                                md_f32, md_dt, pm_f32, pm_dt, b_f32)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(U[request, head, row0 : row0 + ck, :], vn_ub, l2_cache_ctrl=_L2)
                    T.dual_copy(S[request, head, ci, 0:dim_k, 0:bv], s_land, l2_cache_ctrl=_L2)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, bv):
                            s_dt[i, j] = T.cast(s_land[i, j], dtype)
                    T.dual_copy(s_dt, sp_col_l1)

                    # G01 vn = u - w Sp
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(w_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(sp_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, bv):
                            vn_ub[i, j] = T.cast(
                                T.cast(vn_ub[i, j], "float32") - small[i, j], dtype)
                    T.dual_copy(vn_ub, VN[request, head, ci, :, :])

                    # G04 Mt = triu(k q^T); kept on chip, no MT store
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= gi + i, small[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, mt_l1)

                    # MD = Mt do
                    T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(do_l1[0:ck, 0:dim_v], right_nt[0:ck, 0:dim_v])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_v],
                           acc_v[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_v[0:ck, 0:dim_v], md_f32)
                    T.dual_copy(md_f32, MD[request, head, ci, :, :])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, dim_v):
                            md_dt[i, j] = T.cast(md_f32[i, j], dtype)
                    T.dual_copy(md_dt, md_l1)

                    # Pm = w^T k (stored in the compute dtype; the +I stays exact)
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], pm_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            pm_dt[i, j] = T.cast(pm_f32[i, j], dtype)
                    T.dual_copy(pm_dt, PM[request, head, ci, :, :])

                    # G03 qdo = q^T do
                    T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], s_land)

                    # B = qdo - w^T MD
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(md_l1[0:ck, 0:dim_v], right_nt[0:ck, 0:dim_v])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:dim_v],
                           acc_v[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_v[0:ck, 0:dim_v], b_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, dim_v):
                            b_f32[i, j] = s_land[i, j] - b_f32[i, j]
                    T.dual_copy(b_f32, B[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



@functools.lru_cache(maxsize=32)
def _stage1_dual_pb_vn3_b2(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """64x64 S1 v3 horizontal Batch-2 (global pair grid, row-slice landings)."""
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB Stage1 b2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
    half = ck // 2
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch * heads * nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch * heads * nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            small_c = T.alloc_shared((2, half, ck), "float32")
            md_c = T.alloc_shared((2, half, dim_v), "float32")
            pm_c = T.alloc_shared((2, half, ck), "float32")
            s_land_c = T.alloc_shared((2, half, bv), "float32")
            b_land_c = T.alloc_shared((2, half, dim_v), "float32")
            md_store_c = T.alloc_shared((2, half, ck), "float32")
            b_out_c = T.alloc_shared((2, half, ck), "float32")
            mt_dt = T.alloc_shared((half, 2 * ck), dtype)
            md_dt = T.alloc_shared((half, 2 * ck), dtype)
            pm_dt = T.alloc_shared((2, half, ck), dtype)
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1_0 = T.alloc_l1((dim_k, ck), dtype)
            qt_l1_1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1_0 = T.alloc_l1((dim_k, ck), dtype)
            wt_l1_1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            md_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            left_l0_0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_nt_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc_0 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_1 = T.alloc_l0c((ck, ck), "float32")
            acc_v_0 = T.alloc_l0c((ck, bv), "float32")
            acc_v_1 = T.alloc_l0c((ck, bv), "float32")
            acc_ds_0 = T.alloc_l0c((dim_k, bv), "float32")
            acc_ds_1 = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, md_c, pm_c, s_land_c, b_land_c,
                                md_store_c, b_out_c, mt_dt, md_dt, pm_dt)})

            for pstep in T.serial(T.ceildiv(n_pairs, blocks)):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half

                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], qt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], qt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(W[req0, head0, row0_0:row0_0 + ck, :], wt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(W[req1, head1, row0_1:row0_1 + ck, :], wt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)

                    # G04 Mt = triu(k q^T) pairs
                    T.copy(k_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(q_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(k_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(q_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(zero, v, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(mt_dt[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(mt_dt, mt_l1_c)

                    # MD = Mt do pairs
                    T.copy(mt_l1_c[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(do_l1_0[0:ck, 0:dim_v], right_nt_0[0:ck, 0:dim_v])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_v],
                           acc_v_0[0:ck, 0:dim_v], clear_accum=True)
                    T.copy(mt_l1_c[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(do_l1_1[0:ck, 0:dim_v], right_nt_1[0:ck, 0:dim_v])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_v],
                           acc_v_1[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_v_0[0:ck, 0:dim_v], md_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:dim_v], md_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(md_c[0, i, 0])
                            T.simd.vsts(md_store_c[0, i, 0], v, m32)
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(md_dt[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(md_c[1, i, 0])
                            T.simd.vsts(md_store_c[1, i, 0], v, m32)
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(md_dt[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(md_dt, md_l1_c)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(md_store_c[s, 0:half, 0:ck], MD[pair * 2 + s, :, :])

                    # Pm = w^T k pairs
                    T.copy(wt_l1_0[0:dim_k, 0:ck], left_l0_0[0:dim_k, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:dim_k, 0:dim_k])
                    T.gemm(left_l0_0[0:dim_k, 0:ck], right_nt_0[0:dim_k, 0:dim_k],
                           acc_cc_0[0:dim_k, 0:dim_k], clear_accum=True)
                    T.copy(wt_l1_1[0:dim_k, 0:ck], left_l0_1[0:dim_k, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:dim_k, 0:dim_k])
                    T.gemm(left_l0_1[0:dim_k, 0:ck], right_nt_1[0:dim_k, 0:dim_k],
                           acc_cc_1[0:dim_k, 0:dim_k], clear_accum=True)
                    T.dual_copy(acc_cc_0[0:dim_k, 0:dim_k], pm_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:dim_k, 0:dim_k], pm_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(pm_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(pm_dt[0, i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(pm_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(pm_dt[1, i, 0], aa, m16, dist="NORM_B16", extent=64)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(pm_dt[s, 0:half, 0:ck], PM[pair * 2 + s, :, :])

                    # G03 qdo = q^T do pairs (land fp32, wait for MD l1)
                    T.copy(qt_l1_0[0:dim_k, 0:ck], left_l0_0[0:dim_k, 0:ck])
                    T.copy(do_l1_0[0:ck, 0:bv], right_nt_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:dim_k, 0:ck], right_nt_0[0:ck, 0:bv],
                           acc_ds_0[0:dim_k, 0:bv], clear_accum=True)
                    T.copy(qt_l1_1[0:dim_k, 0:ck], left_l0_1[0:dim_k, 0:ck])
                    T.copy(do_l1_1[0:ck, 0:bv], right_nt_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:dim_k, 0:ck], right_nt_1[0:ck, 0:bv],
                           acc_ds_1[0:dim_k, 0:bv], clear_accum=True)
                    # B = qdo - w^T MD pairs
                    T.copy(wt_l1_0[0:dim_k, 0:ck], left_l0_0[0:dim_k, 0:ck])
                    T.copy(md_l1_c[0:ck, 0:dim_v], right_nt_0[0:ck, 0:dim_v])
                    T.gemm(left_l0_0[0:dim_k, 0:ck], right_nt_0[0:ck, 0:dim_v],
                           acc_v_0[0:ck, 0:dim_v], clear_accum=True)
                    T.copy(wt_l1_1[0:dim_k, 0:ck], left_l0_1[0:dim_k, 0:ck])
                    T.copy(md_l1_c[0:ck, ck:2 * ck], right_nt_1[0:ck, 0:dim_v])
                    T.gemm(left_l0_1[0:dim_k, 0:ck], right_nt_1[0:ck, 0:dim_v],
                           acc_v_1[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_ds_0[0:dim_k, 0:bv], s_land_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_ds_1[0:dim_k, 0:bv], s_land_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_v_0[0:ck, 0:dim_v], b_land_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:dim_v], b_land_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half):
                            s = T.simd.vld(s_land_c[0, i, 0])
                            b = T.simd.vld(b_land_c[0, i, 0])
                            T.simd.vsts(b_out_c[0, i, 0], T.simd.vsub(s, b, m32), m32)
                        for i in T.serial(half):
                            s = T.simd.vld(s_land_c[1, i, 0])
                            b = T.simd.vld(b_land_c[1, i, 0])
                            T.simd.vsts(b_out_c[1, i, 0], T.simd.vsub(s, b, m32), m32)
                    for s in T.serial(2):
                        if pair * 2 + s < total_works:
                            T.dual_copy(b_out_c[s, 0:half, 0:ck], B[pair * 2 + s, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage1_dual_pb_vn3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB Stage 1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    threads = min(512, 8 * chunk)
    nc = length // chunk
    works = batch * heads * nc
    half = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            s_land = T.alloc_shared((half, bv), "float32")
            small = T.alloc_shared((half, ck), "float32")
            cc_dt = T.alloc_shared((half, ck), dtype)
            md_f32 = T.alloc_shared((half, dim_v), "float32")
            md_dt = T.alloc_shared((half, dim_v), dtype)
            pm_f32 = T.alloc_shared((half, ck), "float32")
            pm_dt = T.alloc_shared((half, ck), dtype)
            b_f32 = T.alloc_shared((half, dim_v), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            md_l1 = T.alloc_l1((ck, dim_v), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (s_land, small, cc_dt,
                                md_f32, md_dt, pm_f32, pm_dt, b_f32)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck
                    gi = sid * half

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1, l2_cache_ctrl=_L2)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1, l2_cache_ctrl=_L2)

                    # G04 Mt = triu(k q^T); kept on chip, no MT store
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.dual_copy(acc_cc[0:ck, 0:ck], small)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= gi + i, small[i, j], T.float32(0.0)), dtype)
                    T.dual_copy(cc_dt, mt_l1)

                    # MD = Mt do
                    T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(do_l1[0:ck, 0:dim_v], right_nt[0:ck, 0:dim_v])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_v],
                           acc_v[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_v[0:ck, 0:dim_v], md_f32)
                    T.dual_copy(md_f32, MD[request, head, ci, :, :])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, dim_v):
                            md_dt[i, j] = T.cast(md_f32[i, j], dtype)
                    T.dual_copy(md_dt, md_l1)

                    # Pm = w^T k (stored in the compute dtype; the +I stays exact)
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc[0:ck, 0:ck], pm_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, ck):
                            pm_dt[i, j] = T.cast(pm_f32[i, j], dtype)
                    T.dual_copy(pm_dt, PM[request, head, ci, :, :])

                    # G03 qdo = q^T do
                    T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], s_land)

                    # B = qdo - w^T MD
                    T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(md_l1[0:ck, 0:dim_v], right_nt[0:ck, 0:dim_v])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:dim_v],
                           acc_v[0:ck, 0:dim_v], clear_accum=True)
                    T.dual_copy(acc_v[0:ck, 0:dim_v], b_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(half, dim_v):
                            b_f32[i, j] = s_land[i, j] - b_f32[i, j]
                    T.dual_copy(b_f32, B[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

@functools.lru_cache(maxsize=32)
def _stage3_dual_b3_vn3_b2(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    """64x64 S3 horizontally batched by 2 (no T.Stage; shared row/col UB landings).

    Each block owns pairs of independent work items (c0, c1): same-stage GEMM pairs
    land into the two slots of one UB buffer and are consumed by one SimdVF region,
    slot 0 fully first and slot 1 second (32-vreg safety).
    """
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("dual S3 b2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    dk_mad = dim_k // MAD_K
    n_bv = dim_v // bv
    nc = length // chunk
    total_works = batch * heads * nc
    n_pairs = (total_works + 1) // 2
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
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # --- UB row-layout landings (2 slots, contiguous 256 B rows) ---
            small_c = T.alloc_shared((2, half, ck), "float32")
            cc_f32_c = T.alloc_shared((2, half, ck), "float32")
            tk_f32_c = T.alloc_shared((2, half, ck), "float32")
            da_f32_c = T.alloc_shared((2, half, ck), "float32")
            # --- UB column-layout dtype/fp32 staging buffers ---
            sds_dt_c = T.alloc_shared((half, 4 * ck), dtype)
            vn_du_c = T.alloc_shared((half, 4 * ck), dtype)
            out_c = T.alloc_shared((half, 2 * bv), dtype)
            beta_col_dt_0 = T.alloc_shared((ck,), dtype)
            beta_col_dt_1 = T.alloc_shared((ck,), dtype)
            beta_col_0 = T.alloc_shared((ck,), "float32")
            beta_col_1 = T.alloc_shared((ck,), "float32")
            beta_tmp_0 = T.alloc_shared((half,), dtype)
            beta_tmp_1 = T.alloc_shared((half,), dtype)
            dbeta_s_0 = T.alloc_shared((half,), "float32")
            dbeta_s_1 = T.alloc_shared((half,), "float32")
            # --- per-lane L1 inputs ---
            q_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            q_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            k_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            do_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1_0 = T.alloc_l1((ck, dim_v), dtype)
            v_l1_1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1_0 = T.alloc_l1((ck, ck), dtype)
            aw_l1_1 = T.alloc_l1((ck, ck), dtype)
            awt_l1_0 = T.alloc_l1((ck, ck), dtype)
            awt_l1_1 = T.alloc_l1((ck, ck), dtype)
            aut_l1_0 = T.alloc_l1((ck, ck), dtype)
            aut_l1_1 = T.alloc_l1((ck, ck), dtype)
            w_l1_0 = T.alloc_l1((ck, dim_k), dtype)
            w_l1_1 = T.alloc_l1((ck, dim_k), dtype)
            # --- combined L1 buffers: columns are [slot0 | slot1] (or 4 blocks) ---
            sd_l1 = T.alloc_l1((dim_k, 4 * bv), dtype)
            vn_du_l1 = T.alloc_l1((ck, 4 * bv), dtype)
            dwdqk_l1 = T.alloc_l1((ck, 4 * ck), dtype)
            da_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            dp1_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            dg_l1_c = T.alloc_l1((ck, 2 * ck), dtype)
            # --- L0A/L0B per lane ---
            left_l0_0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_l0_1 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            left_t_0 = T.alloc_l0a((ck, ck), dtype)
            left_t_1 = T.alloc_l0a((ck, ck), dtype)
            right_nt_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_nt_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_0 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t_1 = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            # --- L0C per lane ---
            acc_dq_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dq_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw_0 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw_1 = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm_0 = T.alloc_l0c((ck, ck), "float32")
            acc_dm_1 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_0 = T.alloc_l0c((ck, ck), "float32")
            acc_cc_1 = T.alloc_l0c((ck, ck), "float32")
            acc_v_0 = T.alloc_l0c((ck, bv), "float32")
            acc_v_1 = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (small_c, cc_f32_c, tk_f32_c, da_f32_c,
                                sds_dt_c, vn_du_c, out_c,
                                beta_col_dt_0, beta_col_dt_1, beta_col_0, beta_col_1,
                                beta_tmp_0, beta_tmp_1, dbeta_s_0, dbeta_s_1)})

            for pstep in T.Pipelined(T.ceildiv(n_pairs, blocks), num_stages=2):
                pair = pstep * blocks + bx
                if pair < n_pairs:
                    work0 = pair * 2
                    work1 = pair * 2 + 1
                    if total_works % 2 == 1:
                        work1 = T.min(pair * 2 + 1, total_works - 1)
                    valid1 = (pair * 2 + 1) < total_works
                    ci0 = work0 % nc
                    bh0 = work0 // nc
                    req0, head0 = bh0 // heads, bh0 % heads
                    row0_0 = ci0 * ck
                    ci1 = work1 % nc
                    bh1 = work1 // nc
                    req1, head1 = bh1 // heads, bh1 % heads
                    row0_1 = ci1 * ck
                    gi = sid * half

                    # ---------------- prologue: loads both lanes ----------------
                    T.copy(Q[req0, head0, row0_0:row0_0 + ck, :], q_l1_0, l2_cache_ctrl=_L2)
                    T.copy(Q[req1, head1, row0_1:row0_1 + ck, :], q_l1_1, l2_cache_ctrl=_L2)
                    T.copy(K[req0, head0, row0_0:row0_0 + ck, :], k_l1_0, l2_cache_ctrl=_L2)
                    T.copy(K[req1, head1, row0_1:row0_1 + ck, :], k_l1_1, l2_cache_ctrl=_L2)
                    T.copy(DO[req0, head0, row0_0:row0_0 + ck, :], do_l1_0, l2_cache_ctrl=_L2)
                    T.copy(DO[req1, head1, row0_1:row0_1 + ck, :], do_l1_1, l2_cache_ctrl=_L2)
                    T.copy(V[req0, head0, row0_0:row0_0 + ck, :], v_l1_0, l2_cache_ctrl=_L2)
                    T.copy(V[req1, head1, row0_1:row0_1 + ck, :], v_l1_1, l2_cache_ctrl=_L2)
                    T.copy(W[req0, head0, row0_0:row0_0 + ck, :], w_l1_0, l2_cache_ctrl=_L2)
                    T.copy(W[req1, head1, row0_1:row0_1 + ck, :], w_l1_1, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], awt_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], awt_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req0, head0, row0_0:row0_0 + ck, :], aut_l1_0, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AU[req1, head1, row0_1:row0_1 + ck, :], aut_l1_1, transpose=True, l2_cache_ctrl=_L2)
                    T.copy(AW[req0, head0, row0_0:row0_0 + ck, :], aw_l1_0, l2_cache_ctrl=_L2)
                    T.copy(AW[req1, head1, row0_1:row0_1 + ck, :], aw_l1_1, l2_cache_ctrl=_L2)
                    T.copy(BETA[req0, head0, row0_0:row0_0 + ck], beta_col_dt_0, l2_cache_ctrl=_L2)
                    T.copy(BETA[req1, head1, row0_1:row0_1 + ck], beta_col_dt_1, l2_cache_ctrl=_L2)
                    T.dual_copy(U[req0, head0, row0_0:row0_0 + ck, :], vn_du_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(U[req1, head1, row0_1:row0_1 + ck, :], vn_du_c[0:half, ck:2 * ck], l2_cache_ctrl=_L2)
                    T.dual_copy(DVN[req0, head0, ci0, :, :], vn_du_c[0:half, 2 * bv:3 * bv], l2_cache_ctrl=_L2)
                    T.dual_copy(DVN[req1, head1, ci1, :, :], vn_du_c[0:half, 3 * bv:4 * bv], l2_cache_ctrl=_L2)
                    T.dual_copy(S[req0, head0, ci0, 0:dim_k, 0:bv], small_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(S[req1, head1, ci1, 0:dim_k, 0:bv], small_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(DS[req0, head0, ci0, :, :], cc_f32_c[0, 0:half, 0:ck], l2_cache_ctrl=_L2)
                    T.dual_copy(DS[req1, head1, ci1, :, :], cc_f32_c[1, 0:half, 0:ck], l2_cache_ctrl=_L2)

                    # beta init + Sp/DS cast, slot0 then slot1 (no interleaving)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_0[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_0[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_0[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp_0[i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_0[i], zero32, one32, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 2 * ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        packed = T.simd.vld(beta_col_dt_1[0])
                        ea = T.simd.vcvt(packed, "float32", part=0)
                        eb = T.simd.vcvt(packed, "float32", part=1)
                        ebv, _ = T.simd.vintlv(ea, eb)
                        T.simd.vsts(beta_col_1[0], ebv, m32)
                        for i in T.serial(half):
                            bt = T.simd.vld(beta_col_dt_1[gi + i], dist="BRC_B16")
                            T.simd.vsts(beta_tmp_1[i], bt, one16, dist="ONEPT_B16", extent=1)
                            T.simd.vsts(dbeta_s_1[i], zero32, one32, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        one16 = T.simd.pset(16, "PAT_VL1")
                        one32 = T.simd.pset(32, "PAT_VL1")
                        zero32 = T.simd.vdup(T.float32(0.0), "float32")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(sds_dt_c[i, 3 * ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(sds_dt_c, sd_l1)
                    T.dual_copy(V[req0, head0, row0_0:row0_0 + ck, :], sds_dt_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(V[req1, head1, row0_1:row0_1 + ck, :], sds_dt_c[0:half, bv:2 * bv], l2_cache_ctrl=_L2)

                    # G01 pair: vn = u - w Sp  (sp slices 0 and ck)
                    T.copy(w_l1_0[0:ck, 0:dim_k], left_l0_0[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_nt_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:dim_k], right_nt_0[0:dim_k, 0:bv],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(w_l1_1[0:ck, 0:dim_k], left_l0_1[0:ck, 0:dim_k])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_nt_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:dim_k], right_nt_1[0:dim_k, 0:bv],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_v_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            packed = T.simd.vld(vn_du_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            uv, _ = T.simd.vintlv(a0, a1)
                            p = T.simd.vsub(uv, v, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            packed = T.simd.vld(vn_du_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            uv, _ = T.simd.vintlv(a0, a1)
                            p = T.simd.vsub(uv, v, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(vn_du_c, vn_du_l1)

                    # ---------------- main 6-GEMM stage, paired ----------------
                    T.copy(do_l1_0[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dq_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_1[0:ck, 0:bv], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dq_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_0[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(vn_du_l1[0:ck, 0:bv], right_t_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv],
                           acc_dm_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(do_l1_1[0:ck, 0:bv], left_l0_1[0:ck, 0:bv])
                    T.copy(vn_du_l1[0:ck, ck:2 * ck], right_t_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv],
                           acc_dm_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 0:bv], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 2 * ck:3 * ck], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dk_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 3 * ck:4 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dk_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, 0:bv], right_t_0[0:dim_k, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:dim_k, 0:bv],
                           acc_dw_0[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(sd_l1[0:dim_k, ck:2 * ck], right_t_1[0:dim_k, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:dim_k, 0:bv],
                           acc_dw_1[0:ck, 0:dim_k], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:bv])
                    T.copy(v_l1_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:bv], right_t_0[0:ck, 0:bv],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:bv])
                    T.copy(v_l1_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:bv], right_t_1[0:ck, 0:bv],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(aut_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(vn_du_l1[0:ck, 2 * ck:3 * ck], right_nt_0[0:ck, 0:bv])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:bv],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(aut_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(vn_du_l1[0:ck, 3 * ck:4 * ck], right_nt_1[0:ck, 0:bv])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:bv],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_v_0[0:ck, 0:bv], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], small_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vmul(v, bb, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vmul(v, bb, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            vv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, vv, m32), m32)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            vv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, vv, m32), m32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                    T.dual_copy(out_c[0:half, 0:bv], DVO[req0, head0, row0_0:row0_0 + ck, 0:bv])
                    if total_works % 2 == 0:
                        T.dual_copy(out_c[0:half, bv:2 * bv], DVO[req1, head1, row0_1:row0_1 + ck, 0:bv])
                    else:
                        if (pair * 2 + 1) < total_works:
                            T.dual_copy(out_c[0:half, bv:2 * bv], DVO[req1, head1, row0_1:row0_1 + ck, 0:bv])

                    # ---------------- dw / dqk landing and VF -> combined L1 ----------------
                    T.dual_copy(acc_dw_0[0:ck, 0:dim_k], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dw_1[0:ck, 0:dim_k], small_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_dm_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dm_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            p = T.simd.vmuls(v, T.float32(-1.0), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            p = T.simd.vmuls(v, T.float32(-1.0), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 2 * ck], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="le")
                            x = T.simd.vsel(v, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(vn_du_c[i, 3 * ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(vn_du_c, dwdqk_l1)

                    # ---------------- G07/G08/G13b/G15 paired ----------------
                    T.copy(dwdqk_l1[0:ck, 2 * ck:3 * ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dq_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 3 * ck:4 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dq_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 2 * ck:3 * ck], left_t_0[0:ck, 0:ck])
                    T.copy(q_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, 3 * ck:4 * ck], left_t_1[0:ck, 0:ck])
                    T.copy(q_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(dwdqk_l1[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_v_0[0:ck, 0:bv], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(dwdqk_l1[0:ck, ck:2 * ck], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_v_1[0:ck, 0:bv], clear_accum=True)
                    T.copy(dwdqk_l1[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                    T.copy(dwdqk_l1[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=False)

                    # ---------------- grouped landing: dq, tk, dAinv ----------------
                    T.dual_copy(acc_dq_0[0:ck, 0:dim_k], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dq_1[0:ck, 0:dim_k], cc_f32_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_v_0[0:ck, 0:bv], tk_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_v_1[0:ck, 0:bv], tk_f32_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], da_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], da_f32_c[1, 0:half, 0:ck])
                    T.dual_copy(K[req0, head0, row0_0:row0_0 + ck, :], sds_dt_c[0:half, 0:bv], l2_cache_ctrl=_L2)
                    T.dual_copy(K[req1, head1, row0_1:row0_1 + ck, :], sds_dt_c[0:half, bv:2 * bv], l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c[0:half, 0:ck], DQ[req0, head0, row0_0:row0_0 + ck, :])
                    if total_works % 2 == 0:
                        T.dual_copy(out_c[0:half, ck:2 * ck], DQ[req1, head1, row0_1:row0_1 + ck, :])
                    else:
                        if (pair * 2 + 1) < total_works:
                            T.dual_copy(out_c[0:half, ck:2 * ck], DQ[req1, head1, row0_1:row0_1 + ck, :])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half):
                            tk = T.simd.vld(tk_f32_c[0, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, 0])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            kv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(tk, kv, m32), m32)
                        for i in T.serial(half):
                            tk = T.simd.vld(tk_f32_c[1, i, 0])
                            packed = T.simd.vld(sds_dt_c[i, ck])
                            a0 = T.simd.vcvt(packed, "float32", part=0)
                            a1 = T.simd.vcvt(packed, "float32", part=1)
                            kv, _ = T.simd.vintlv(a0, a1)
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(tk, kv, m32), m32)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        beta_vec = T.simd.vld(beta_col_0[0])
                        for i in T.serial(half):
                            v = T.simd.vld(da_f32_c[0, i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        beta_vec = T.simd.vld(beta_col_1[0])
                        for i in T.serial(half):
                            v = T.simd.vld(da_f32_c[1, i, 0])
                            p = T.simd.vmul(v, beta_vec, m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, da_l1_c)

                    # ---------------- G17 X = Aw^T dAinv, paired ----------------
                    T.copy(awt_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(da_l1_c[0:ck, 0:ck], right_nt_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], clear_accum=True)
                    T.copy(awt_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(da_l1_c[0:ck, ck:2 * ck], right_nt_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, dp1_l1_c)

                    # ---------------- G18 dP = X Aw^T, paired ----------------
                    T.copy(dp1_l1_c[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(aw_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(dp1_l1_c[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(aw_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], cc_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], cc_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            v = T.simd.vld(cc_f32_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vmuls(T.simd.vmul(v, bb, m32), T.float32(-1.0), m32)
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            x = T.simd.vsel(p, zero, cond)
                            o = T.simd.vcvt(x, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(out_c, dg_l1_c)

                    # ---------------- G19/G20/G21 paired ----------------
                    T.copy(k_l1_0[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_t_0[0:ck, 0:ck],
                           acc_cc_0[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(k_l1_1[0:ck, 0:ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_t_1[0:ck, 0:ck],
                           acc_cc_1[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.copy(dg_l1_c[0:ck, 0:ck], left_l0_0[0:ck, 0:ck])
                    T.copy(k_l1_0[0:ck, 0:dim_k], right_nt_0[0:ck, 0:dim_k])
                    T.gemm(left_l0_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1_c[0:ck, ck:2 * ck], left_l0_1[0:ck, 0:ck])
                    T.copy(k_l1_1[0:ck, 0:dim_k], right_nt_1[0:ck, 0:dim_k])
                    T.gemm(left_l0_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dg_l1_c[0:ck, 0:ck], left_t_0[0:ck, 0:ck])
                    T.gemm(left_t_0[0:ck, 0:ck], right_nt_0[0:ck, 0:dim_k],
                           acc_dk_0[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)
                    T.copy(dg_l1_c[0:ck, ck:2 * ck], left_t_1[0:ck, 0:ck])
                    T.gemm(left_t_1[0:ck, 0:ck], right_nt_1[0:ck, 0:dim_k],
                           acc_dk_1[0:ck, 0:dim_k], transpose_A=True, clear_accum=False)

                    # ---------------- kk / dk landing, dbeta, stores ----------------
                    T.dual_copy(acc_cc_0[0:ck, 0:ck], small_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_cc_1[0:ck, 0:ck], small_c[1, 0:half, 0:ck])
                    T.dual_copy(acc_dk_0[0:ck, 0:dim_k], da_f32_c[0, 0:half, 0:ck])
                    T.dual_copy(acc_dk_1[0:ck, 0:dim_k], da_f32_c[1, 0:half, 0:ck])
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32_c[0, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small_c[0, i, 0])
                            T.simd.vsts(small_c[0, i, 0], T.simd.vmul(v, neg, m32), m32)
                        for i in T.serial(half):
                            dp = T.simd.vld(cc_f32_c[1, i, 0])
                            cond = T.simd.vcmps(idx, gi + i, op="lt")
                            sel = T.simd.vsel(dp, zero, cond)
                            neg = T.simd.vmuls(sel, T.float32(-1.0), m32)
                            v = T.simd.vld(small_c[1, i, 0])
                            T.simd.vsts(small_c[1, i, 0], T.simd.vmul(v, neg, m32), m32)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[0, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_0[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_0[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                        for i in T.serial(half):
                            v = T.simd.vld(small_c[1, i, 0])
                            s1 = T.simd.vcadd(v, full)
                            s2 = T.simd.vcadd(s1, rv32)
                            s3 = T.simd.vcadd(s2, rv16)
                            s4 = T.simd.vcadd(s3, rv8)
                            s5 = T.simd.vcadd(s4, rv4)
                            s6 = T.simd.vcadd(s5, rv2)
                            old = T.simd.vld(dbeta_s_1[i], dist="BRC_B32")
                            T.simd.vsts(dbeta_s_1[i], T.simd.vadd(old, s6, full), one,
                                        dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        for i in T.serial(half):
                            dk = T.simd.vld(da_f32_c[0, i, 0])
                            tk = T.simd.vld(tk_f32_c[0, i, 0])
                            bb = T.simd.vld(beta_col_0[gi + i], dist="BRC_B32")
                            p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, 0], aa, m16, dist="NORM_B16", extent=64)
                        for i in T.serial(half):
                            dk = T.simd.vld(da_f32_c[1, i, 0])
                            tk = T.simd.vld(tk_f32_c[1, i, 0])
                            bb = T.simd.vld(beta_col_1[gi + i], dist="BRC_B32")
                            p = T.simd.vadd(dk, T.simd.vmul(tk, bb, m32), m32)
                            o = T.simd.vcvt(p, dtype, part=0, sat=False)
                            aa, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(out_c[i, ck], aa, m16, dist="NORM_B16", extent=64)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        zero = T.simd.vdup(T.float32(0.0), "float32")
                        idx = T.simd.vci(0, "int32", "INC_ORDER")
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        rv32 = T.simd.pset(32, "PAT_VL32")
                        rv16 = T.simd.pset(32, "PAT_VL16")
                        rv8 = T.simd.pset(32, "PAT_VL8")
                        rv4 = T.simd.pset(32, "PAT_VL4")
                        rv2 = T.simd.pset(32, "PAT_VL2")
                        m16v = T.simd.pset(16, "PAT_VL32")
                        v = T.simd.vld(dbeta_s_0[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp_0[0], aa, m16v, dist="NORM_B16", extent=32)
                        v = T.simd.vld(dbeta_s_1[0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        aa, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(beta_tmp_1[0], aa, m16v, dist="NORM_B16", extent=32)
                    T.dual_copy(out_c[0:half, 0:ck], DKO[req0, head0, row0_0:row0_0 + ck, :])
                    T.copy(beta_tmp_0, DBETA[req0, head0, row0_0 + gi:row0_0 + gi + half])
                    if total_works % 2 == 0:
                        T.dual_copy(out_c[0:half, ck:2 * ck], DKO[req1, head1, row0_1:row0_1 + ck, :])
                        T.copy(beta_tmp_1, DBETA[req1, head1, row0_1 + gi:row0_1 + gi + half])
                    else:
                        if (pair * 2 + 1) < total_works:
                            T.dual_copy(out_c[0:half, ck:2 * ck], DKO[req1, head1, row0_1:row0_1 + ck, :])
                            T.copy(beta_tmp_1, DBETA[req1, head1, row0_1 + gi:row0_1 + gi + half])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_seg_pass1(batch, heads, length, dim_k, dim_v, chunk, dtype, nseg=4, nlow=0):
    """S2 P=4 segmented scan, Pass 1 (3 * B*H blocks in one launch).

    Blocks 0..BH-1 evaluate seg 3 (highest chunks) from dS=0, write DS/DVN and
    the exit state to CARRY[...,2].  Blocks BH..3BH-1 build the transfer pair
    (T_SEG, E_SEG) for seg 2 and seg 1 reading only PM and B.
    """
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB segment Pass1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    bh = batch * heads
    works = (nseg - 1) * bh
    half_k = dim_k // 2
    half_c = ck // 2
    if nseg == 4 and nlow > 0:
        assert 3 * nlow < nc
        sizes = [nc - 3 * nlow, nlow, nlow, nlow]
    else:
        base, rem = nc // nseg, nc % nseg
        sizes = [base + (1 if k < rem else 0) for k in range(nseg)]
    hi_excl = [nc]
    lo = [0] * nseg
    for k in range(nseg):
        lo[k] = hi_excl[k] - sizes[k]
        hi_excl.append(lo[k])
    max_tr = max(sizes[1:nseg - 1])
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        CARRY: T.Tensor((batch, heads, 3, dim_k, dim_v), "float32"),
        T_SEG: T.Tensor((batch, heads, 2, dim_k, dim_k), "float32"),
        E_SEG: T.Tensor((batch, heads, 2, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            role = bx // bh
            bh_idx = bx % bh
            request, head = bh_idx // heads, bh_idx % heads
            gi = sid * half_k
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            md_ub = T.alloc_shared((half_c, bv), "float32")
            tseg = T.alloc_shared((half_k, dim_k), "float32")
            eseg = T.alloc_shared((half_k, dim_v), "float32")
            et_land = T.alloc_shared((2, half_k, bv), "float32")
            et_dt = T.alloc_shared((half_k, 2 * bv), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            et_l1 = T.alloc_l1((dim_k, 2 * bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small, md_ub,
                                tseg, eseg, et_land, et_dt)})

            if role == 0:
                # seg 3: original single-chunk recurrence from dS = 0
                with T.SimdVF():
                    mask32 = T.simd.pset(32)
                    zero = T.simd.vdup(T.float32(0.0), "float32")
                    for i in T.serial(half_k):
                        T.simd.vsts(ds[i, 0], zero, mask32)
                for it in T.serial(sizes[0]):
                    ci = nc - 1 - it
                    row0 = ci * ck
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(ds, DS[request, head, ci, :, :])
                    T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)
                    T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                    T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.copy(k_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            s = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                    T.dual_copy(B[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            q = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vadd(v, q, m32), m32)
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    T.dual_copy(MD[request, head, ci, :, :], md_ub, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_c):
                            v = T.simd.vld(small[i, 0])
                            d = T.simd.vld(md_ub[i, 0])
                            o = T.simd.vcvt(T.simd.vadd(v, d, m32), dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(du_ub, DVN[request, head, ci, :, :])
                T.dual_copy(ds, CARRY[request, head, nseg - 2, :, :])
            else:
                # seg 2 (role 1) / seg 1 (role 2): build transfer pair T_SEG / E_SEG.
                # Shared PM load, combined E/T cast+upload, combined landing + one VF.
                hi_start = T.if_then_else(role == 1, hi_excl[1], hi_excl[2])
                seg_len = T.if_then_else(role == 1, sizes[1], sizes[2])
                slot = role - 1
                with T.SimtVF(threads=256):
                    for i, j in T.Parallel(half_k, dim_k):
                        tseg[i, j] = T.if_then_else(j == gi + i, T.float32(1.0), T.float32(0.0))
                    for i, j in T.Parallel(half_k, dim_v):
                        eseg[i, j] = T.float32(0.0)
                for it in T.serial(max_tr):
                    if it < seg_len:
                        ci = hi_start - 1 - it
                        T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                        # cast E and T into one combined dtype buffer (slot E then T)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half_k):
                                v = T.simd.vld(eseg[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                a, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(et_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half_k):
                                v = T.simd.vld(tseg[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                a, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(et_dt[i, bv], a, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(et_dt, et_l1)
                        # PM loaded once into L0A; E and T share it
                        T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                        T.copy(et_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_ds[0:dim_k, 0:bv], clear_accum=True)
                        T.copy(et_l1[0:dim_k, bv:2 * bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_v[0:dim_k, 0:bv], clear_accum=True)
                        # combined landing: slot0=E product, slot1=T product
                        T.dual_copy(acc_ds[0:dim_k, 0:bv], et_land[0, 0:half_k, 0:bv])
                        T.dual_copy(acc_v[0:dim_k, 0:bv], et_land[1, 0:half_k, 0:bv])
                        T.dual_copy(B[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                        # one VF: E fully first, then T
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half_k):
                                e = T.simd.vld(eseg[i, 0])
                                p = T.simd.vld(et_land[0, i, 0])
                                b = T.simd.vld(ds_land[i, 0])
                                T.simd.vsts(eseg[i, 0],
                                            T.simd.vadd(T.simd.vsub(e, p, m32), b, m32), m32)
                            for i in T.serial(half_k):
                                t = T.simd.vld(tseg[i, 0])
                                p = T.simd.vld(et_land[1, i, 0])
                                T.simd.vsts(tseg[i, 0], T.simd.vsub(t, p, m32), m32)
                T.dual_copy(tseg, T_SEG[request, head, slot, :, :])
                T.dual_copy(eseg, E_SEG[request, head, slot, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_seg_pass2(batch, heads, length, dim_k, dim_v, chunk, dtype, nseg=4):
    """S2 P=4 segmented scan, Pass 2: two tiny serial carry combines (B*H blocks)."""
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB segment Pass2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    works = batch * heads
    half_k = dim_k // 2

    @T.prim_func
    def main(
        T_SEG: T.Tensor((batch, heads, 2, dim_k, dim_k), "float32"),
        E_SEG: T.Tensor((batch, heads, 2, dim_k, dim_v), "float32"),
        CARRY: T.Tensor((batch, heads, 3, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            t_f32 = T.alloc_shared((half_k, dim_k), "float32")
            t_dt = T.alloc_shared((half_k, bv), dtype)
            st_f32 = T.alloc_shared((half_k, dim_v), "float32")
            st_dt = T.alloc_shared((half_k, bv), dtype)
            st_land = T.alloc_shared((half_k, bv), "float32")
            e_ub = T.alloc_shared((half_k, bv), "float32")
            t_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            st_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((dim_k, MAD_K), dtype)
            right_nt = T.alloc_l0b((dim_k, bv), dtype)
            acc = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (t_f32, t_dt, st_f32, st_dt, st_land, e_ub)})
            for it in T.serial(nseg - 2):
                t_slot = it
                cin = nseg - 2 - it
                cout = nseg - 3 - it
                T.dual_copy(T_SEG[request, head, t_slot, :, :], t_f32)
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(t_f32[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(t_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(t_dt, t_l1)
                T.dual_copy(CARRY[request, head, cin, :, :], st_f32)
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(st_f32[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(st_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(st_dt, st_l1)
                T.copy(t_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                T.copy(st_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                       acc[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc[0:dim_k, 0:bv], st_land)
                T.dual_copy(E_SEG[request, head, t_slot, :, :], e_ub)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        a = T.simd.vld(st_land[i, 0])
                        e = T.simd.vld(e_ub[i, 0])
                        T.simd.vsts(st_land[i, 0], T.simd.vadd(a, e, m32), m32)
                T.dual_copy(st_land, CARRY[request, head, cout, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_seg_eval(batch, heads, length, dim_k, dim_v, chunk, dtype, nseg=4, nlow=0):
    """S2 P=4 segmented scan, Pass 3: evaluate seg 2/1/0 from CARRY init state."""
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB segment eval only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    bh = batch * heads
    works = (nseg - 1) * bh
    half_k = dim_k // 2
    half_c = ck // 2
    if nseg == 4 and nlow > 0:
        assert 3 * nlow < nc
        sizes = [nc - 3 * nlow, nlow, nlow, nlow]
    else:
        base, rem = nc // nseg, nc % nseg
        sizes = [base + (1 if k < rem else 0) for k in range(nseg)]
    hi_excl = [nc]
    lo = [0] * nseg
    for k in range(nseg):
        lo[k] = hi_excl[k] - sizes[k]
        hi_excl.append(lo[k])
    max_len = max(sizes[1:nseg])
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
        CARRY: T.Tensor((batch, heads, 3, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            role = bx // bh
            bh_idx = bx % bh
            request, head = bh_idx // heads, bh_idx % heads
            if nseg == 3:
                hi_start = T.if_then_else(role == 0, hi_excl[1], hi_excl[2])
                seg_len = T.if_then_else(role == 0, sizes[1], sizes[2])
            else:
                hi_start = T.if_then_else(role == 0, hi_excl[1],
                                          T.if_then_else(role == 1, hi_excl[2], hi_excl[3]))
                seg_len = T.if_then_else(role == 0, sizes[1],
                                         T.if_then_else(role == 1, sizes[2], sizes[3]))
            slot = (nseg - 2) - role
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            md_ub = T.alloc_shared((half_c, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small, md_ub)})
            T.dual_copy(CARRY[request, head, slot, :, :], ds)
            for it in T.serial(max_len):
                if it < seg_len:
                    ci = hi_start - 1 - it
                    row0 = ci * ck
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(ds, DS[request, head, ci, :, :])
                    T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)
                    T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                    T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.copy(k_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            s = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                    T.dual_copy(B[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            q = T.simd.vld(ds_land[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vadd(v, q, m32), m32)
                    T.dual_copy(acc_v[0:ck, 0:bv], small)
                    T.dual_copy(MD[request, head, ci, :, :], md_ub, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_c):
                            v = T.simd.vld(small[i, 0])
                            d = T.simd.vld(md_ub[i, 0])
                            o = T.simd.vcvt(T.simd.vadd(v, d, m32), dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(du_ub, DVN[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_seg_pass1_dvn3(batch, heads, length, dim_k, dim_v, chunk, dtype, nseg=4, nlow=0):
    """S2 P=4 segmented scan, Pass 1 (3 * B*H blocks in one launch).

    Blocks 0..BH-1 evaluate seg 3 (highest chunks) from dS=0, write DS/DVN and
    the exit state to CARRY[...,2].  Blocks BH..3BH-1 build the transfer pair
    (T_SEG, E_SEG) for seg 2 and seg 1 reading only PM and B.
    """
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB segment Pass1 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    bh = batch * heads
    works = (nseg - 1) * bh
    half_k = dim_k // 2
    half_c = ck // 2
    if nseg == 4 and nlow > 0:
        assert 3 * nlow < nc
        sizes = [nc - 3 * nlow, nlow, nlow, nlow]
    else:
        base, rem = nc // nseg, nc % nseg
        sizes = [base + (1 if k < rem else 0) for k in range(nseg)]
    hi_excl = [nc]
    lo = [0] * nseg
    for k in range(nseg):
        lo[k] = hi_excl[k] - sizes[k]
        hi_excl.append(lo[k])
    max_tr = max(sizes[1:nseg - 1])
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        CARRY: T.Tensor((batch, heads, 3, dim_k, dim_v), "float32"),
        T_SEG: T.Tensor((batch, heads, 2, dim_k, dim_k), "float32"),
        E_SEG: T.Tensor((batch, heads, 2, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            role = bx // bh
            bh_idx = bx % bh
            request, head = bh_idx // heads, bh_idx % heads
            gi = sid * half_k
            ds = T.alloc_shared((half_k, dim_v), "float32")
            b_ub = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            tseg = T.alloc_shared((half_k, dim_k), "float32")
            eseg = T.alloc_shared((half_k, dim_v), "float32")
            et_land = T.alloc_shared((2, half_k, bv), "float32")
            et_dt = T.alloc_shared((half_k, 2 * bv), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            et_l1 = T.alloc_l1((dim_k, 2 * bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, b_ub, ds_land, ds_dt,
                                tseg, eseg, et_land, et_dt)})

            if role == 0:
                # seg 3: original single-chunk recurrence from dS = 0
                with T.SimdVF():
                    mask32 = T.simd.pset(32)
                    zero = T.simd.vdup(T.float32(0.0), "float32")
                    for i in T.serial(half_k):
                        T.simd.vsts(ds[i, 0], zero, mask32)
                for it in T.serial(sizes[0]):
                    ci = nc - 1 - it
                    T.dual_copy(ds, DS[bh_idx * nc + ci, :, :])
                    T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(B[request, head, ci, :, :], b_ub, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)
                    T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                    T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            s = T.simd.vld(ds_land[i, 0])
                            q = T.simd.vld(b_ub[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vadd(T.simd.vsub(v, s, m32), q, m32), m32)
                T.dual_copy(ds, CARRY[request, head, nseg - 2, :, :])
            else:
                # seg 2 (role 1) / seg 1 (role 2): build transfer pair T_SEG / E_SEG.
                # Shared PM load, combined E/T cast+upload, combined landing + one VF.
                hi_start = T.if_then_else(role == 1, hi_excl[1], hi_excl[2])
                seg_len = T.if_then_else(role == 1, sizes[1], sizes[2])
                slot = role - 1
                with T.SimtVF(threads=256):
                    for i, j in T.Parallel(half_k, dim_k):
                        tseg[i, j] = T.if_then_else(j == gi + i, T.float32(1.0), T.float32(0.0))
                    for i, j in T.Parallel(half_k, dim_v):
                        eseg[i, j] = T.float32(0.0)
                for it in T.serial(max_tr):
                    if it < seg_len:
                        ci = hi_start - 1 - it
                        T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                        # cast E and T into one combined dtype buffer (slot E then T)
                        with T.SimdVF():
                            m16 = T.simd.pset(16, "PAT_VL64")
                            for i in T.serial(half_k):
                                v = T.simd.vld(eseg[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                a, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(et_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                            for i in T.serial(half_k):
                                v = T.simd.vld(tseg[i, 0])
                                o = T.simd.vcvt(v, dtype, part=0, sat=False)
                                a, _ = T.simd.vdintlv(o, o)
                                T.simd.vsts(et_dt[i, bv], a, m16, dist="NORM_B16", extent=64)
                        T.dual_copy(et_dt, et_l1)
                        # PM loaded once into L0A; E and T share it
                        T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                        T.copy(et_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_ds[0:dim_k, 0:bv], clear_accum=True)
                        T.copy(et_l1[0:dim_k, bv:2 * bv], right_nt[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                               acc_v[0:dim_k, 0:bv], clear_accum=True)
                        # combined landing: slot0=E product, slot1=T product
                        T.dual_copy(acc_ds[0:dim_k, 0:bv], et_land[0, 0:half_k, 0:bv])
                        T.dual_copy(acc_v[0:dim_k, 0:bv], et_land[1, 0:half_k, 0:bv])
                        T.dual_copy(B[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                        # one VF: E fully first, then T
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for i in T.serial(half_k):
                                e = T.simd.vld(eseg[i, 0])
                                p = T.simd.vld(et_land[0, i, 0])
                                b = T.simd.vld(ds_land[i, 0])
                                T.simd.vsts(eseg[i, 0],
                                            T.simd.vadd(T.simd.vsub(e, p, m32), b, m32), m32)
                            for i in T.serial(half_k):
                                t = T.simd.vld(tseg[i, 0])
                                p = T.simd.vld(et_land[1, i, 0])
                                T.simd.vsts(tseg[i, 0], T.simd.vsub(t, p, m32), m32)
                T.dual_copy(tseg, T_SEG[request, head, slot, :, :])
                T.dual_copy(eseg, E_SEG[request, head, slot, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})




@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_seg_eval_dvn3(batch, heads, length, dim_k, dim_v, chunk, dtype, nseg=4, nlow=0):
    """S2 P=4 segmented scan, Pass 3: evaluate seg 2/1/0 from CARRY init state."""
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB segment eval only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    bh = batch * heads
    works = (nseg - 1) * bh
    half_k = dim_k // 2
    half_c = ck // 2
    if nseg == 4 and nlow > 0:
        assert 3 * nlow < nc
        sizes = [nc - 3 * nlow, nlow, nlow, nlow]
    else:
        base, rem = nc // nseg, nc % nseg
        sizes = [base + (1 if k < rem else 0) for k in range(nseg)]
    hi_excl = [nc]
    lo = [0] * nseg
    for k in range(nseg):
        lo[k] = hi_excl[k] - sizes[k]
        hi_excl.append(lo[k])
    max_len = max(sizes[1:nseg])
    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
        CARRY: T.Tensor((batch, heads, 3, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            role = bx // bh
            bh_idx = bx % bh
            request, head = bh_idx // heads, bh_idx % heads
            if nseg == 3:
                hi_start = T.if_then_else(role == 0, hi_excl[1], hi_excl[2])
                seg_len = T.if_then_else(role == 0, sizes[1], sizes[2])
            else:
                hi_start = T.if_then_else(role == 0, hi_excl[1],
                                          T.if_then_else(role == 1, hi_excl[2], hi_excl[3]))
                seg_len = T.if_then_else(role == 0, sizes[1],
                                         T.if_then_else(role == 1, sizes[2], sizes[3]))
            slot = (nseg - 2) - role
            ds = T.alloc_shared((half_k, dim_v), "float32")
            b_ub = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, b_ub, ds_land, ds_dt)})
            T.dual_copy(CARRY[request, head, slot, :, :], ds)
            for it in T.serial(max_len):
                if it < seg_len:
                    ci = hi_start - 1 - it
                    row0 = ci * ck
                    T.dual_copy(ds, DS[bh_idx * nc + ci, :, :])
                    T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                    T.dual_copy(B[request, head, ci, :, :], b_ub, l2_cache_ctrl=_L2)
                    with T.SimdVF():
                        m16 = T.simd.pset(16, "PAT_VL64")
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            o = T.simd.vcvt(v, dtype, part=0, sat=False)
                            a, _ = T.simd.vdintlv(o, o)
                            T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                    T.dual_copy(ds_dt, ds_col_l1)
                    T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                    T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in T.serial(half_k):
                            v = T.simd.vld(ds[i, 0])
                            s = T.simd.vld(ds_land[i, 0])
                            q = T.simd.vld(b_ub[i, 0])
                            T.simd.vsts(ds[i, 0], T.simd.vadd(T.simd.vsub(v, s, m32), q, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})




@functools.lru_cache(maxsize=32)
def _stage2_dual_pb_dvn3(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB Stage 2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch * heads * nc, dim_k, dim_v), "float32"),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            b_ub = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, b_ub, ds_land, ds_dt)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    T.simd.vsts(ds[i, 0], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.dual_copy(ds, DS[bx * nc + ci, :, :])
                T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)
                T.dual_copy(B[request, head, ci, :, :], b_ub, l2_cache_ctrl=_L2)
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(ds_dt, ds_col_l1)
                T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        q = T.simd.vld(b_ub[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vadd(T.simd.vsub(v, s, m32), q, m32), m32)

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})



@functools.lru_cache(maxsize=32)
def _stage2_dual_pb(batch, heads, length, dim_k, dim_v, chunk, dtype):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("PB Stage 2 only serves chunk=dim_k=dim_v=64")
    ck, bv = chunk, pl["bv"]
    nc = length // chunk
    works = batch * heads
    half_k = dim_k // 2
    half_c = ck // 2

    _L2 = _l2_streaming_hint(batch, heads, length, dim_k, dim_v, chunk)

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        MD: T.Tensor((batch, heads, nc, ck, dim_v), "float32"),
        PM: T.Tensor((batch, heads, nc, dim_k, dim_k), dtype),
        B: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, dim_v), dtype),
    ):
        with T.MixedKernel(works, sids=2) as (bx, sid):
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((half_k, dim_v), "float32")
            ds_land = T.alloc_shared((half_k, bv), "float32")
            ds_dt = T.alloc_shared((half_k, bv), dtype)
            du_ub = T.alloc_shared((half_c, bv), dtype)
            small = T.alloc_shared((half_c, bv), "float32")
            md_ub = T.alloc_shared((half_c, bv), "float32")
            b_ub = T.alloc_shared((half_k, bv), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            pm_l1 = T.alloc_l1((dim_k, dim_k), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small, md_ub, b_ub)})

            with T.SimdVF():
                mask32 = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0.0), "float32")
                for i in T.serial(half_k):
                    T.simd.vsts(ds[i, 0], zero, mask32)

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1, l2_cache_ctrl=_L2)
                T.dual_copy(ds, DS[request, head, ci, :, :])
                T.copy(PM[request, head, ci, :, :], pm_l1, l2_cache_ctrl=_L2)

                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        o = T.simd.vcvt(v, dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(ds_dt[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(ds_dt, ds_col_l1)

                # state-critical: Pm dS
                T.copy(pm_l1[0:dim_k, 0:dim_k], left_l0[0:dim_k, 0:dim_k])
                T.copy(ds_col_l1[0:dim_k, 0:bv], right_nt[0:dim_k, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:dim_k], right_nt[0:dim_k, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                # dvn term: k dS (independent of the state update)
                T.copy(k_l1[0:ck, 0:dim_k], left_l0[0:ck, 0:dim_k])
                T.gemm(left_l0[0:ck, 0:dim_k], right_nt[0:dim_k, 0:bv],
                       acc_v[0:ck, 0:bv], clear_accum=True)

                T.dual_copy(acc_ds[0:dim_k, 0:bv], ds_land)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        s = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vsub(v, s, m32), m32)
                T.dual_copy(B[request, head, ci, :, :], ds_land, l2_cache_ctrl=_L2)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    for i in T.serial(half_k):
                        v = T.simd.vld(ds[i, 0])
                        q = T.simd.vld(ds_land[i, 0])
                        T.simd.vsts(ds[i, 0], T.simd.vadd(v, q, m32), m32)
                T.dual_copy(acc_v[0:ck, 0:bv], small)
                T.dual_copy(MD[request, head, ci, :, :], md_ub, l2_cache_ctrl=_L2)
                with T.SimdVF():
                    m32 = T.simd.pset(32)
                    m16 = T.simd.pset(16, "PAT_VL64")
                    for i in T.serial(half_c):
                        v = T.simd.vld(small[i, 0])
                        d = T.simd.vld(md_ub[i, 0])
                        o = T.simd.vcvt(T.simd.vadd(v, d, m32), dtype, part=0, sat=False)
                        a, _ = T.simd.vdintlv(o, o)
                        T.simd.vsts(du_ub[i, 0], a, m16, dist="NORM_B16", extent=64)
                T.dual_copy(du_ub, DVN[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})

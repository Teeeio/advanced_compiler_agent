"""Compile-only probes: stock tilelang (no ScopedMix) auto-mix with cross-core calls."""
import sys
import tilelang
import tilelang.ascend.language as T

M, H, S = 32, 5120, 1536
DT = "bfloat16"
BM, BN1, BK1, NS1 = 32, 64, 512, 2
BN2, BK2, NS2 = 192, 128, 3

@T.prim_func
def probe_cross(
    A: T.Tensor((M, H), DT),
    W: T.Tensor((2 * S, H), DT),
    WD: T.Tensor((H, S), DT),
    ACT: T.Tensor((M, S), DT),
    OUT: T.Tensor((M, H), DT),
):
    with T.Kernel(28) as bid:
        # phase-1-like op: T.gemm (cube) + dual_copy (mix) so kernel is mix
        a1 = T.alloc_l1((BM, BK1), DT)
        bg = T.alloc_l1((BN1, BK1), DT)
        cg = T.alloc_l0c((BM, BN1), "float32")
        cv = T.alloc_shared((BM // 2, BN1), "float32")
        co = T.alloc_shared((BM // 2, BN1), DT)
        if bid < 24:
            n0 = bid * BN1
            for kk in T.Pipelined(H // BK1, num_stages=NS1):
                T.copy(A[0:BM, kk * BK1:(kk + 1) * BK1], a1)
                T.copy(W[n0:n0 + BN1, kk * BK1:(kk + 1) * BK1], bg)
                T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(kk == 0))
            T.dual_copy(cg, cv)
            with T.SimdVF():
                full = T.simd.pset(32)
                for r in T.serial(BM // 2):
                    v = T.simd.vld(cv[r, 0])
                    T.simd.vsts(co[r, 0], T.simd.vcvt(v, DT, round="ROUND_R", sat=False, part=0), full, dist="PK_B32")
            T.dual_copy(co, ACT[0:BM, n0:n0 + BN1])
        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)
        T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 14)
        # phase-2-like op: down gemm
        a1d = T.alloc_l1((BM, BK2), DT)
        b1d = T.alloc_l1((BN2, BK2), DT)
        c0d = T.alloc_l0c((BM, BN2), "float32")
        if bid < 27:
            n0d = bid * BN2
            an2 = T.min(BN2, H - n0d)
            for kk in T.Pipelined(S // BK2, num_stages=NS2):
                T.copy(ACT[0:BM, kk * BK2:(kk + 1) * BK2], a1d)
                T.copy(WD[n0d:n0d + an2, kk * BK2:(kk + 1) * BK2], b1d[:an2, :])
                T.gemm(a1d, b1d, c0d, transpose_B=True, clear_accum=(kk == 0))
            T.copy(c0d, OUT[0:BM, n0d:n0d + an2], l2_cache_ctrl="WBH_FV")

try:
    prog = tilelang.compile(probe_cross, target="ascend", out_idx=[4])
    print("COMPILE_OK")
    src = prog.get_kernel_source()
    open("/tmp/stock_automix_probe.asc", "w").write(src)
    for i, l in enumerate(src.splitlines(), 1):
        if any(k in l for k in ("__mix__", "__vector__", "__cube__", "ASC_IS_", "asc_sync_inter", "asc_sync_block")):
            print(i, l.strip()[:140])
except Exception as e:
    print("COMPILE_FAIL", type(e).__name__, str(e)[:1500])

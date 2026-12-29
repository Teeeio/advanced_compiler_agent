import sys
sys.path.insert(0, "/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install")
import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

assert hasattr(tilelang.ascend.transform, "ScopedMixExtractCube")
SFU = "ftz_true"
PASS_CFG = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE.value: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC.value: False,
}

m, H, S = 32, 5120, 1536
dtype = "bfloat16"
bm = 32
bn1, bk1, ns1 = 64, 512, 2
nt1 = S // bn1  # 24
bn2, bk2, ns2 = 192, 128, 2
nt2 = (H + bn2 - 1) // bn2  # 27
blocks = 28


@T.prim_func
def mega(
    Hidden: T.Tensor((m, H), dtype),
    Wgu: T.Tensor((2 * S, H), dtype),
    Wdown: T.Tensor((H, S), dtype),
    ACT: T.Tensor((m, S), dtype),
    RAW: T.Tensor((m, 2 * S), dtype),
    OUT: T.Tensor((m, H), dtype),
):
    with T.Kernel(blocks) as bid:
        with T.Cube():
            a1 = T.alloc_l1((bm, bk1), dtype)
            bg = T.alloc_l1((bn1, bk1), dtype)
            bu = T.alloc_l1((bn1, bk1), dtype)
            cg = T.alloc_l0c((bm, bn1), "float32")
            cu = T.alloc_l0c((bm, bn1), "float32")
            a1d = T.alloc_l1((bm, bk2), dtype)
            b1d = T.alloc_l1((bn2, bk2), dtype)
            c0d = T.alloc_l0c((bm, bn2), "float32")
            T.annotate_buffer_versions({a1: ns1, bg: ns1, bu: ns1, a1d: ns2, b1d: ns2})
            if bid < nt1:
                n0 = bid * bn1
                for kk in T.Pipelined(H // bk1, num_stages=ns1):
                    k0 = kk * bk1
                    T.copy(Hidden[0:bm, k0 : k0 + bk1], a1)
                    T.copy(Wgu[n0 : n0 + bn1, k0 : k0 + bk1], bg)
                    T.copy(Wgu[S + n0 : S + n0 + bn1, k0 : k0 + bk1], bu)
                    T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(kk == 0))
                    T.gemm(a1, bu, cu, transpose_B=True, clear_accum=(kk == 0))
                T.copy(cg, RAW[0:bm, n0 : n0 + bn1], l2_cache_ctrl="WBH_FV")
                T.copy(cu, RAW[0:bm, S + n0 : S + n0 + bn1], l2_cache_ctrl="WBH_FV")
                T.ascend_cross_core_set_flag(2, "PIPE_FIX", 0)
            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 1)
            if bid < nt2:
                n0d = bid * bn2
                an2 = T.min(bn2, H - n0d)
                for kk in T.Pipelined(S // bk2, num_stages=ns2):
                    k0 = kk * bk2
                    T.copy(ACT[0:bm, k0 : k0 + bk2], a1d)
                    T.copy(Wdown[n0d : n0d + an2, k0 : k0 + bk2], b1d[:an2, :])
                    T.gemm(a1d, b1d, c0d, transpose_B=True, clear_accum=(kk == 0))
                T.copy(c0d, OUT[0:bm, n0d : n0d + an2], l2_cache_ctrl="WBH_FV")
        with T.Vector() as sid:
            half = bm // 2
            g_ub = T.alloc_shared((half, bn1), dtype)
            u_ub = T.alloc_shared((half, bn1), dtype)
            o_ub = T.alloc_shared((half, bn1), dtype)
            if bid < nt1:
                T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 0)
                n0 = bid * bn1
                r0 = sid * half
                T.copy(RAW[r0 : r0 + half, n0 : n0 + bn1], g_ub)
                T.copy(RAW[r0 : r0 + half, S + n0 : S + n0 + bn1], u_ub)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.vdup(T.float32(1), "float32", full)
                    for r in T.serial(half):
                        g = T.simd.vcvt(
                            T.simd.vld(g_ub[r, 0], dist="UNPK_B16"), "float32", part=0
                        )
                        u = T.simd.vcvt(
                            T.simd.vld(u_ub[r, 0], dist="UNPK_B16"), "float32", part=0
                        )
                        num = T.simd.vmul(g, u, full)
                        den = T.simd.vadd(
                            one,
                            T.simd.vexp(T.simd.vneg(g, full), full, precision=SFU),
                            full,
                        )
                        y = T.simd.vdiv(num, den, full, precision=SFU)
                        T.simd.vsts(
                            o_ub[r, 0],
                            T.simd.vcvt(y, dtype, round="ROUND_R", sat=False, part=0),
                            full,
                            dist="PK_B32",
                        )
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(o_ub, ACT[r0 : r0 + half, n0 : n0 + bn1])
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 14)
            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)


def main():
    prog = tilelang.compile(mega, target="ascend", out_idx=[], pass_configs=PASS_CFG)
    print("COMPILE_OK")
    src = prog.get_kernel_source()
    open("/tmp/mega_glm45.asc", "w").write(src)
    for i, ln in enumerate(src.splitlines(), 1):
        if any(k in ln for k in ("__mix__", "ASC_IS_", "asc_sync_inter", "asc_sync_block", "asc_sync_intra")):
            print(i, ln.strip()[:150])
    torch.manual_seed(0)
    hidden = (torch.randn(m, H, dtype=torch.bfloat16, device="npu") * 0.1)
    wgu = (torch.randn(2 * S, H, dtype=torch.bfloat16, device="npu") * 0.05)
    wd = (torch.randn(H, S, dtype=torch.bfloat16, device="npu") * 0.05)
    act = torch.zeros(m, S, dtype=torch.bfloat16, device="npu")
    raw = torch.zeros(m, 2 * S, dtype=torch.bfloat16, device="npu")
    out = torch.zeros(m, H, dtype=torch.bfloat16, device="npu")
    torch.npu.synchronize()
    prog(hidden, wgu, wd, act, raw, out)
    torch.npu.synchronize()
    g = hidden.float() @ wgu[:S].float().T
    u = hidden.float() @ wgu[S:].float().T
    ref_act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
    ref = ref_act.float() @ wd.float().T
    diff = (out.float() - ref).abs()
    rel = diff.max().item() / (ref.abs().max().item() + 1e-6)
    print("RUN max_abs=%.5g rel=%.5g act_maxdiff=%.5g" % (
        diff.max().item(), rel, (act.float() - ref_act.float()).abs().max().item()))
    print("RAW gate maxdiff=%.5g up maxdiff=%.5g" % (
        (raw[:, :S].float() - g.to(torch.bfloat16).float()).abs().max().item(),
        (raw[:, S:].float() - u.to(torch.bfloat16).float()).abs().max().item()))
    ad = (act.float() - ref_act.float()).abs()
    print("ACT rowdiff", [float(ad[i*8:(i+1)*8].max()) for i in range(4)])
    print("ACT coldiff", [float(ad[:, j*256:(j+1)*256].max()) for j in range(6)])
    # race stress: 20 random repeats
    for it in range(20):
        h2 = torch.randn(m, H, dtype=torch.bfloat16, device="npu") * 0.1
        wg2 = torch.randn(2 * S, H, dtype=torch.bfloat16, device="npu") * 0.05
        wd2 = torch.randn(H, S, dtype=torch.bfloat16, device="npu") * 0.05
        prog(h2, wg2, wd2, act, raw, out)
        torch.npu.synchronize()
        g2 = h2.float() @ wg2[:S].float().T
        u2 = h2.float() @ wg2[S:].float().T
        r2 = (torch.nn.functional.silu(g2) * u2).to(torch.bfloat16).float() @ wd2.float().T
        d2 = (out.float() - r2).abs().max().item() / (r2.abs().max().item() + 1e-6)
        if d2 > 1e-2:
            print("RACE/ACC FAIL iter", it, d2)
            return
    print("STRESS_20_PASS")
    # quick timing
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    for _ in range(3):
        prog(hidden, wgu, wd, act, raw, out)
    torch.npu.synchronize()
    s.record()
    for _ in range(20):
        prog(hidden, wgu, wd, act, raw, out)
    e.record()
    torch.npu.synchronize()
    print("avg_wall_us=%.2f" % (s.elapsed_time(e) * 1000 / 20))


if __name__ == "__main__":
    main()

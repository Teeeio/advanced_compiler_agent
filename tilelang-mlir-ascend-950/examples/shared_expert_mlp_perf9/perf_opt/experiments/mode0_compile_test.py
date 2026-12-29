import tilelang
import tilelang.ascend.language as T

@T.prim_func
def barrier_kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
    with T.Kernel(4) as bid:
        ub = T.alloc_shared((32,), "float32")
        T.copy(A[bid * 32 : (bid + 1) * 32], ub)
        # mode 0 -> asc_sync_inter_arrive/wait (ffts_cross_core_sync mode=0)
        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)
        T.ascend_cross_core_wait_flag(0, "PIPE_S", 14)
        T.copy(ub, B[bid * 32 : (bid + 1) * 32])

prog = tilelang.compile(barrier_kernel, target="ascend", out_idx=-1)
print("COMPILE_OK", type(prog))
src = prog.get_kernel_source() if hasattr(prog, "get_kernel_source") else None
if src:
    for ln in src.splitlines():
        if "sync_inter" in ln or "ffts" in ln or "wait_flag_dev" in ln or "__global__" in ln:
            print("SRC:", ln.strip())

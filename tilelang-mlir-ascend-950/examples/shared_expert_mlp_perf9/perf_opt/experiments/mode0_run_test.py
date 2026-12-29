import torch, torch_npu, tilelang
import tilelang.ascend.language as T

NB = 4
@T.prim_func
def barrier_kernel(INIT: T.Tensor((NB, 8), "float32"), VAL: T.Tensor((NB, 8), "float32"), OUT: T.Tensor((NB, 8), "float32")):
    with T.Kernel(NB) as bid:
        ub = T.alloc_shared((8,), "float32")
        T.copy(INIT[bid, :], ub)
        T.copy(ub, VAL[bid, :])
        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)
        T.ascend_cross_core_wait_flag(0, "PIPE_S", 14)
        nb = (bid + 1) % NB
        T.copy(VAL[nb, :], ub)
        T.copy(ub, OUT[bid, :])

prog = tilelang.compile(barrier_kernel, target="ascend", out_idx=-1)
init = torch.arange(NB, dtype=torch.float32).unsqueeze(1).repeat(1, 8).npu() + 1.0
val = torch.zeros_like(init)
for it in range(20):
    val.zero_()
    out = prog(init, val)
    torch.npu.synchronize()
    exp = init.roll(-1, dims=0)
    ok = torch.allclose(out.cpu(), exp.cpu())
    if not ok:
        print("FAIL iter", it, out.cpu()); break
else:
    print("MODE0_BARRIER_PASS")

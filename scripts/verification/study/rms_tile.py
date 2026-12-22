"""910B2C 混合 RMSNorm。TileLang 计算每行 FP32 平方和，NPU 框架完成归一化和加权。"""
if __package__:
    from .rms import CASES as WORKLOADS, OP, check, inputs
else:
    from rms import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="hybrid") for case, cfg in WORKLOADS.items()
         if case.startswith(("llama-8b-prefill-", "llama-13b-prefill-", "llama-70b-prefill-"))}
WIDTHS = {"tl_sumsq_256": 256, "tl_sumsq_512": 512}


def variants(case):
    return {k: f"TileLang 每片 8 行 × {w} 列归约平方和，含框架 rsqrt、缩放和类型转换"
            for k, w in WIDTHS.items()}


def build(case, variant):
    import torch
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def sumsq(m, n, kind, block):
        @T.prim_func
        def main(A: T.Tensor((m, n), kind), C: T.Tensor((m,), "float32")):
            with T.Kernel(m // 16, is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * 8
                x = T.alloc_ub((8, block), kind)
                xf = T.alloc_ub((8, block), "float32")
                square = T.alloc_ub((8, block), "float32")
                acc = T.alloc_ub((8, block), "float32")
                sums = T.alloc_ub((8,), "float32")
                with T.Scope("V"):
                    T.copy(A[row, 0], x)
                    T.barrier_all()
                    T.tile.cast(xf, x, "CAST_NONE", 8 * block)
                    T.barrier_all()
                    T.tile.mul(acc, xf, xf)
                    T.barrier_all()
                    for k in T.serial(n // block - 1):
                        T.copy(A[row, (k + 1) * block], x)
                        T.barrier_all()
                        T.tile.cast(xf, x, "CAST_NONE", 8 * block)
                        T.barrier_all()
                        T.tile.mul(square, xf, xf)
                        T.barrier_all()
                        T.tile.add(acc, acc, square)
                        T.barrier_all()
                    T.reduce_sum(acc, sums, dim=-1)
                    T.barrier_all()
                    T.copy(sums, C[row])

        return main

    cfg = CASES[case]
    rows, cols = cfg["shape"]
    kernel = sumsq(rows, cols, cfg["dtype"], WIDTHS[variant])

    def run(x, weight):
        inv = torch.rsqrt(kernel(x) / cols + cfg["eps"])
        y = x.float().mul_(inv.unsqueeze(-1))
        return y.mul_(weight.float()).to(x.dtype)

    return run

"""910B2C TileLang Amax。沿用 amax 原始随机输入、归约轴和逐元素零容差。"""
if __package__:
    from .amax import CASES as WORKLOADS, OP, check, inputs
else:
    from amax import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()}
WIDTHS = {"tl_amax_128": 128, "tl_amax_256": 256}


def variants(case):
    return {k: f"每个向量子核处理 16 行，按 {w} 列在 UB 中合并 FP32 最大值" for k, w in WIDTHS.items()}


def build(case, variant):
    cfg = CASES[case]
    width = WIDTHS[variant]
    rows, cols = cfg["shape"][-2:]
    planes = 1 if cfg["dim"] == -1 else cfg["shape"][0]
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def reduce_rows(m, n, groups, kind, block):
        @T.prim_func
        def main(A: T.Tensor((groups * m, n), kind), C: T.Tensor((m,), kind)):
            with T.Kernel(m // 32, is_npu=True) as (cid, vid):
                r = (cid * 2 + vid) * 16
                raw = T.alloc_ub((16, block), kind)
                acc = T.alloc_ub((16, block), "float32")
                tile = T.alloc_ub((16, block), "float32")
                maxima = T.alloc_ub((16,), "float32")
                out = T.alloc_ub((16,), kind)
                with T.Scope("V"):
                    # 第一片初始化，避免全负输入被零覆盖。
                    if kind == "float32":
                        T.copy(A[r, 0], acc)
                    else:
                        T.copy(A[r, 0], raw)
                        T.barrier_all()
                        T.tile.cast(acc, raw, "CAST_NONE", 16 * block)
                    T.barrier_all()
                    for k in T.serial(groups * (n // block) - 1):
                        row = r + ((k + 1) // (n // block)) * m
                        col = (k + 1) % (n // block) * block
                        if kind == "float32":
                            T.copy(A[row, col], tile)
                        else:
                            T.copy(A[row, col], raw)
                            T.barrier_all()
                            T.tile.cast(tile, raw, "CAST_NONE", 16 * block)
                        T.barrier_all()
                        T.tile.max(acc, acc, tile)
                        T.barrier_all()
                    T.reduce_max(acc, maxima, dim=-1)
                    T.barrier_all()
                    if kind == "float32":
                        T.copy(maxima, C[r])
                    else:
                        T.tile.cast(out, maxima, "CAST_RINT", 16)
                        T.barrier_all()
                        T.copy(out, C[r])

        return main

    kernel = reduce_rows(rows, cols, planes, cfg["dtype"], width)
    if planes == 1:
        return kernel
    # [4,128,4096] 只合并前两维的视图。同一行号的四个平面在 UB 中归约。
    return lambda x: kernel(x.view(planes * rows, cols))

"""910B2C 有权重 RMSNorm。保持 512 列归约，只放大归一化与权重回写分块。"""
from math import prod

if __package__:
    from . import rms_native
else:
    import rms_native

OP = rms_native.OP
inputs = rms_native.inputs
check = rms_native.check
CASES = {case: cfg for case, cfg in rms_native.CASES.items()
         if case.startswith(("llama-8b-prefill-", "llama-70b-prefill-"))}


def variants(case):
    return {
        "tl_rms_512": "八行一组，512 列归约，512 列归一化与回写",
        "tl_rms_512_store4096": "八行一组，512 列归约，4096 列归一化与回写",
    }


def build(case, variant):
    # 405B 只供下游验证，未参与本模块的策略提炼。
    if case not in CASES and case not in ("llama-405b-prefill-bfloat16", "llama-405b-prefill-float16"):
        raise KeyError(case)
    if variant == "tl_rms_512":
        return rms_native.build(case, "tl_rms_512")
    if variant != "tl_rms_512_store4096":
        raise ValueError(variant)
    cfg = rms_native.CASES[case]
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def norm(m, n, kind, block, store, eps):
        @T.prim_func
        def main(A: T.Tensor((m, n), kind), W: T.Tensor((1, n), kind), C: T.Tensor((m, n), kind)):
            with T.Kernel(m // 16, is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * 8
                x = T.alloc_ub((8, block), kind)
                xf = T.alloc_ub((8, block), "float32")
                square = T.alloc_ub((8, block), "float32")
                acc = T.alloc_ub((8, block), "float32")
                sums = T.alloc_ub((8,), "float32")
                mean = T.alloc_ub((8,), "float32")
                inv = T.alloc_ub((8,), "float32")
                w = T.alloc_ub((1, store), kind)
                wf = T.alloc_ub((1, store), "float32")
                src = T.alloc_ub((1, store), kind)
                values = T.alloc_ub((1, store), "float32")
                scaled = T.alloc_ub((1, store), "float32")
                dst = T.alloc_ub((1, store), kind)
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
                    T.tile.mul(mean, sums, 1.0 / n)
                    T.barrier_all()
                    T.tile.add(mean, mean, eps)
                    T.barrier_all()
                    T.tile.rsqrt(inv, mean)
                    T.barrier_all()
                    for k in T.serial(n // store):
                        T.copy(W[0, k * store], w)
                        T.barrier_all()
                        T.tile.cast(wf, w, "CAST_NONE", store)
                        T.barrier_all()
                        for i in T.serial(8):
                            T.copy(A[row + i, k * store], src)
                            T.barrier_all()
                            T.tile.cast(values, src, "CAST_NONE", store)
                            T.barrier_all()
                            T.tile.mul(scaled, values, inv[i])
                            T.barrier_all()
                            T.tile.mul(values, scaled, wf)
                            T.barrier_all()
                            T.tile.cast(dst, values, "CAST_RINT", store)
                            T.barrier_all()
                            T.copy(dst, C[row + i, k * store])
                            T.barrier_all()

        return main

    rows, cols = prod(cfg["shape"][:-1]), cfg["shape"][-1]
    kernel = norm(rows, cols, cfg["dtype"], 512, 4096, cfg["eps"])
    return lambda x, weight: kernel(x.view(rows, cols), weight.view(1, cols)).view_as(x)

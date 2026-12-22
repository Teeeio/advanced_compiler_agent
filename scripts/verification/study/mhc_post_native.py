"""MHCPost 的 910B2C TileLang 实现。系数按 8 个 FP32 整块读取。"""
if __package__:
    from .mhc_post import CASES as WORKLOADS, OP, check, inputs
else:
    from mhc_post import CASES as WORKLOADS, OP, check, inputs

# hidden-1280 只有 4 个系数，不能读满一个 32 字节块。
CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()
         if cfg["shape"][0] * cfg["streams"] % 8 == 0}


def variants(case):
    return {
        "tl_mhc_half": "每个向量子核按半行融合外积、残差和 BF16 转换",
        "tl_mhc_full": "每个向量子核按整行融合外积、残差和 BF16 转换",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def mhc(b, n, streams, width):
        @T.prim_func
        def main(X: T.Tensor((b, n), "bfloat16"), H: T.Tensor((b * streams,), "float32"),
                 R: T.Tensor((b * streams, n), "bfloat16"), Y: T.Tensor((b * streams, n), "bfloat16")):
            with T.Kernel(b * streams * n // (2 * width), is_npu=True) as (cid, vid):
                lane = cid * 2 + vid
                row = lane // (n // width)
                col = lane % (n // width) * width
                x = T.alloc_ub((1, width), "bfloat16")
                r = T.alloc_ub((1, width), "bfloat16")
                h = T.alloc_ub((8,), "float32")
                xf = T.alloc_ub((1, width), "float32")
                rf = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                with T.Scope("V"):
                    T.copy(X[row // streams, col], x)
                    T.copy(H[row // 8 * 8], h)
                    T.copy(R[row, col], r)
                    T.barrier_all()
                    T.tile.cast(xf, x, "CAST_NONE", width)
                    T.tile.cast(rf, r, "CAST_NONE", width)
                    T.barrier_all()
                    T.tile.mul(product, xf, h[row % 8])
                    T.barrier_all()
                    T.tile.add(xf, product, rf)
                    T.barrier_all()
                    T.tile.cast(y, xf, "CAST_RINT", width)
                    T.barrier_all()
                    T.copy(y, Y[row, col])

        return main

    b, n = CASES[case]["shape"]
    kernel = mhc(b, n, CASES[case]["streams"], n // 2 if variant == "tl_mhc_half" else n)
    return lambda x, h, r: kernel(x, h.view(-1), r.view(-1, n)).view_as(r)

"""910B2C 混合实现。框架做前级分解，TileLang 融合末级蝶形、归一化和舍入。"""
import math

if __package__:
    from . import hadamard
else:
    import hadamard

OP, inputs, check = hadamard.OP, hadamard.inputs, hadamard.check
CASES = {case: dict(cfg, backend="hybrid") for case, cfg in hadamard.CASES.items()}


def variants(case):
    return {
        "torch_kron_mm": hadamard.variants(case)["torch_kron_mm"],
        "tl_final_butterfly": "以 FP32 矩阵乘法完成两半子变换，TileLang 完成最后一层及归一化",
    }


def build(case, variant):
    if variant == "torch_kron_mm":
        return hadamard.build(case, variant)
    if variant != "tl_final_butterfly":
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def butterfly(m, h, group, scale, kind):
        @T.prim_func
        def main(A: T.Tensor((m, 2 * h), "float32"), C: T.Tensor((m, 2 * h), kind)):
            with T.Kernel(m // (2 * group), is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * group
                a = T.alloc_ub((group, h), "float32")
                b = T.alloc_ub((group, h), "float32")
                plus = T.alloc_ub((group, h), "float32")
                minus = T.alloc_ub((group, h), "float32")
                left = T.alloc_ub((group, h), kind)
                right = T.alloc_ub((group, h), kind)
                with T.Scope("V"):
                    T.copy(A[row, 0], a)
                    T.copy(A[row, h], b)
                    T.barrier_all()
                    T.tile.add(plus, a, b)
                    T.tile.sub(minus, a, b)
                    T.barrier_all()
                    T.tile.mul(a, plus, scale)
                    T.tile.mul(b, minus, scale)
                    T.barrier_all()
                    T.tile.cast(left, a, "CAST_RINT", group * h)
                    T.tile.cast(right, b, "CAST_RINT", group * h)
                    T.barrier_all()
                    T.copy(left, C[row, 0])
                    T.copy(right, C[row, h])

        return main

    cfg = CASES[case]
    rows, n = cfg["shape"]
    base = cfg["base_order"]
    half = n // (2 * base)
    inner = min(128, half)
    outer = half // inner
    group = 8 if half == 64 else 1
    kernel = butterfly(rows * base, half, group, 1.0 / math.sqrt(n), cfg["dtype"])

    def run(x):
        v = x.float()
        if base > 1:
            # B20 与 H128 沿独立轴作用，先乘 B20 以保留末级蝶形。归一化仍用原宽度 n。
            v = hadamard._matrix(base, x.device).T @ v.reshape(rows, base, 2 * half)
        v = v.reshape(-1, inner) @ hadamard._matrix(inner, x.device)
        if outer > 1:
            v = hadamard._matrix(outer, x.device).T @ v.reshape(-1, outer, inner)
        return kernel(v.reshape(rows * base, 2 * half)).view_as(x)

    return run

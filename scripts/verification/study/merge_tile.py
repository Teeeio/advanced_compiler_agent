"""910B2C 混合实现。框架处理无效状态和 LSE，TileLang 在 UB 融合 FP32 加权与回写。"""
if __package__:
    from . import merge
else:
    import merge

OP, inputs, check = merge.OP, merge.inputs, merge.check
CASES = {case: dict(cfg, backend="hybrid") for case, cfg in merge.CASES.items()}


def variants(case):
    return {
        "torch_mask_input": merge.variants(case)["torch_mask_input"],
        "tl_weighted_sum": "按 16 行读取权重，在 UB 转 FP32、加权求和并舍入到输入精度",
    }


def build(case, variant):
    if variant == "torch_mask_input":
        return merge.build(case, variant)
    if variant != "tl_weighted_sum":
        raise ValueError(variant)
    import torch
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def weighted_sum(m, n, kind):
        @T.prim_func
        def main(A: T.Tensor((m, n), kind), B: T.Tensor((m, n), kind),
                 WA: T.Tensor((m,), "float32"), WB: T.Tensor((m,), "float32"),
                 C: T.Tensor((m, n), kind)):
            with T.Kernel(m // 32, is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * 16
                wa = T.alloc_ub((16,), "float32")
                wb = T.alloc_ub((16,), "float32")
                a = T.alloc_ub((1, n), kind)
                b = T.alloc_ub((1, n), kind)
                af = T.alloc_ub((1, n), "float32")
                bf = T.alloc_ub((1, n), "float32")
                left = T.alloc_ub((1, n), "float32")
                right = T.alloc_ub((1, n), "float32")
                dst = T.alloc_ub((1, n), kind)
                with T.Scope("V"):
                    T.copy(WA[row], wa)
                    T.copy(WB[row], wb)
                    T.barrier_all()
                    for i in T.serial(16):
                        T.copy(A[row + i, 0], a)
                        T.copy(B[row + i, 0], b)
                        T.barrier_all()
                        T.tile.cast(af, a, "CAST_NONE", n)
                        T.tile.cast(bf, b, "CAST_NONE", n)
                        T.barrier_all()
                        T.tile.mul(left, af, wa[i])
                        T.tile.mul(right, bf, wb[i])
                        T.barrier_all()
                        T.tile.add(af, left, right)
                        T.barrier_all()
                        T.tile.cast(dst, af, "CAST_RINT", n)
                        T.barrier_all()
                        T.copy(dst, C[row + i, 0])
                        T.barrier_all()

        return main

    cfg = CASES[case]
    tokens, heads, width = cfg["shape"]
    kernel = weighted_sum(tokens * heads, width, cfg["dtype"])

    def run(va, sa, vb, sb):
        peak = torch.maximum(sa, sb)
        peak = peak.masked_fill(peak == -torch.inf, 0.0)
        a, b = (sa - peak).exp(), (sb - peak).exp()
        total = a + b
        denom = total.clamp_min(1.0)
        # 无效状态中的 NaN 必须先清除，不能仅依赖零权重。
        va = va.masked_fill((sa == -torch.inf).unsqueeze(-1), 0.0)
        vb = vb.masked_fill((sb == -torch.inf).unsqueeze(-1), 0.0)
        v = kernel(va.view(-1, width), vb.view(-1, width), (a / denom).flatten(), (b / denom).flatten())
        return v.view_as(va), total.log() + peak

    return run

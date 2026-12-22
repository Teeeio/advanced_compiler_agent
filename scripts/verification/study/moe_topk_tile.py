"""FusedTopK 混合对照。仅 8 个所选专家的 FP32 权重求和使用 TileLang。"""
if __package__:
    from . import moe_topk
else:
    import moe_topk

OP, inputs, check = moe_topk.OP, moe_topk.inputs, moe_topk.check
CASES = {name: dict(cfg, backend="hybrid") for name, cfg in moe_topk.CASES.items()
         if cfg["shape"][0] % 32 == 0 and cfg["k"] == 8}
ROWS = {"tl_route_sum8": 8, "tl_route_sum16": 16}


def variants(case):
    return {name: f"每向量核归约 {rows} 行 × 8 列 FP32 路由权重，框架选专家并归一化"
            for name, rows in ROWS.items()}


def build(case, variant):
    import torch
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def route_sum(m, rows):
        @T.prim_func
        def main(A: T.Tensor((m, 8), "float32"), C: T.Tensor((m,), "float32")):
            with T.Kernel(m // (2 * rows), is_npu=True) as (cid, vid):
                r = (cid * 2 + vid) * rows
                values = T.alloc_ub((rows, 8), "float32")
                sums = T.alloc_ub((rows,), "float32")
                with T.Scope("V"):
                    T.copy(A[r, 0], values)
                    T.barrier_all()
                    T.reduce_sum(values, sums, dim=-1)
                    T.barrier_all()
                    T.copy(sums, C[r])

        return main

    cfg = CASES[case]
    kernel = route_sum(cfg["shape"][0], ROWS[variant])

    def run(x, bias=None):
        scores = x.float().softmax(-1) if cfg["scoring"] == "softmax" else x.float().sigmoid()
        selection = scores if bias is None else scores + bias
        if cfg["groups"] > 1:
            group = selection.reshape(len(x), cfg["groups"], -1)
            totals = torch.topk(group, 2, dim=2).values.sum(2)
            kept = totals.topk(cfg["keep"]).indices
            allowed = torch.zeros_like(totals, dtype=torch.bool).scatter_(1, kept, True)
            selection = group.masked_fill(~allowed[:, :, None], -torch.inf).flatten(1)
        ids = selection.topk(8, sorted=False).indices
        values = scores.gather(1, ids).contiguous()
        return values / kernel(values).unsqueeze(1) * cfg["scale"], ids.int()

    return run

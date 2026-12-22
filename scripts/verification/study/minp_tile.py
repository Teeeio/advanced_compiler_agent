"""MinP partial or full FP32 row maxima on 910B2C. Log and mask stay in torch."""
if __package__:
    from . import minp
else:
    import minp

OP, inputs, check = minp.OP, minp.inputs, minp.check
CASES = {case: dict(cfg, backend="hybrid") for case, cfg in minp.CASES.items()}


def variants(case):
    return {
        "torch_masked_fill": minp.variants(case)["torch_masked_fill"],
        "tl_max_masked_fill": "TileLang 分块归约 FP32 最大值，分段行由框架合并，再按原阈值写掩码",
    }


def layout(rows, vocab):
    # Give each vector core exactly 16 complete segments. No padded rows.
    parts = 1 if rows % 32 == 0 else 32
    cols = vocab // parts
    block = max(w for w in range(8, 257, 8) if cols % w == 0)
    return rows * parts, cols, block


def build(case, variant):
    if variant == "torch_masked_fill":
        return minp.build(case, variant)
    if variant != "tl_max_masked_fill":
        raise ValueError(variant)
    import torch
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def reduce_rows(m, n, width):
        @T.prim_func
        def main(A: T.Tensor((m, n), "float32"), C: T.Tensor((m,), "float32")):
            with T.Kernel(m // 32, is_npu=True) as (cid, vid):
                r = (cid * 2 + vid) * 16
                acc = T.alloc_ub((16, width), "float32")
                tile = T.alloc_ub((16, width), "float32")
                maxima = T.alloc_ub((16,), "float32")
                with T.Scope("V"):
                    T.copy(A[r, 0], acc)
                    T.barrier_all()
                    for k in T.serial(n // width - 1):
                        T.copy(A[r, (k + 1) * width], tile)
                        T.barrier_all()
                        T.tile.max(acc, acc, tile)
                        T.barrier_all()
                    T.reduce_max(acc, maxima, dim=-1)
                    T.barrier_all()
                    T.copy(maxima, C[r])

        return main

    rows, vocab = CASES[case]["shape"]
    m, n, width = layout(rows, vocab)
    kernel = reduce_rows(m, n, width)

    def run(logits, p):
        values = logits.float()
        maxima = kernel(values.view(m, n))
        if m != rows:
            maxima = maxima.view(rows, -1).amax(-1)
        return logits.masked_fill(values < (maxima + p.log())[:, None], -torch.inf)

    return run

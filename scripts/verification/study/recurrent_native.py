"""SSDRecurrentFwdOp 的单组规格。两个 TileLang 内核完成状态更新及投影归约。"""
if __package__:
    from .recurrent import CASES as WORKLOADS, OP, check, inputs
else:
    from recurrent import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()}
GROUPS = {"tl_ssd_step16": 16, "tl_ssd_step32": 32}


def variants(case):
    return {name: f"每向量子核更新 {width} 个通道，复用单组 B/C，第二个内核做 FP32 投影归约"
            for name, width in GROUPS.items()}


def build(case, variant):
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def update(b, h, p, n, kind, width):
        @T.prim_func
        def main(A: T.Tensor((h * p, n), "float32"), D: T.Tensor((b * h * p,), "float32"),
                 X: T.Tensor((b * h * p,), kind), B: T.Tensor((b, n), kind),
                 C: T.Tensor((b, n), kind), S: T.Tensor((b * h * p, n), "float32"),
                 Y: T.Tensor((2 * b * h * p, n), "float32")):
            with T.Kernel(b * h * p // (2 * width), is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * width
                batch = row // (h * p)
                dt = T.alloc_ub((width,), "float32")
                raw = T.alloc_ub((width,), kind)
                x = T.alloc_ub((width,), "float32")
                dx = T.alloc_ub((width,), "float32")
                u = T.alloc_ub((1, n), kind)
                v = T.alloc_ub((1, n), kind)
                bf = T.alloc_ub((1, n), "float32")
                cf = T.alloc_ub((1, n), "float32")
                a = T.alloc_ub((1, n), "float32")
                old = T.alloc_ub((1, n), "float32")
                da = T.alloc_ub((1, n), "float32")
                decay = T.alloc_ub((1, n), "float32")
                delta = T.alloc_ub((1, n), "float32")
                scaled = T.alloc_ub((1, n), "float32")
                state = T.alloc_ub((1, n), "float32")
                product = T.alloc_ub((1, n), "float32")
                with T.Scope("V"):
                    T.copy(D[row], dt)
                    T.copy(X[row], raw)
                    T.copy(B[batch, 0], u)
                    T.copy(C[batch, 0], v)
                    T.barrier_all()
                    T.tile.cast(x, raw, "CAST_NONE", width)
                    T.tile.cast(bf, u, "CAST_NONE", n)
                    T.tile.cast(cf, v, "CAST_NONE", n)
                    T.barrier_all()
                    T.tile.mul(dx, dt, x)
                    T.barrier_all()
                    for i in T.serial(width):
                        # A 在批次间共享，每个通道仍读取完整的 N 个衰减参数。
                        T.copy(A[row % (h * p) + i, 0], a)
                        T.copy(S[row + i, 0], old)
                        T.barrier_all()
                        T.tile.mul(da, a, dt[i])
                        T.tile.mul(delta, bf, dx[i])
                        T.barrier_all()
                        T.tile.exp(decay, da)
                        T.barrier_all()
                        T.tile.mul(scaled, decay, old)
                        T.barrier_all()
                        T.tile.add(state, scaled, delta)
                        T.barrier_all()
                        T.tile.mul(product, state, cf)
                        T.copy(state, Y[row + i, 0])
                        T.barrier_all()
                        T.copy(product, Y[b * h * p + row + i, 0])
                        T.barrier_all()

        return main

    @tl.jit(out_idx=[-1])
    def project(m, n, width):
        @T.prim_func
        def main(A: T.Tensor((m, n), "float32"), Y: T.Tensor((m,), "float32")):
            with T.Kernel(m // (2 * width), is_npu=True) as (cid, vid):
                row = (cid * 2 + vid) * width
                src = T.alloc_ub((width, n), "float32")
                dst = T.alloc_ub((width,), "float32")
                with T.Scope("V"):
                    T.copy(A[row, 0], src)
                    T.barrier_all()
                    T.reduce_sum(src, dst, dim=-1)
                    T.barrier_all()
                    T.copy(dst, Y[row])

        return main

    cfg = CASES[case]
    b, h, p, n = cfg["shape"]
    rows = b * h * p
    width = GROUPS[variant]
    step = update(b, h, p, n, cfg["dtype"], width)
    reduce = project(rows, n, width)

    def run(a, dt, x, b_in, c_in, state):
        pair = step(a.view(-1, n), dt.view(-1), x.view(-1), b_in.view(b, n), c_in.view(b, n), state.view(-1, n))
        return reduce(pair[rows:]).view_as(x), pair[:rows].view_as(state)

    return run

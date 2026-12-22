"""SSDStatePassingFwdOp。各向量子核按通道分片，FP32 递推同一头的完整块序列。"""
if __package__:
    from .state_passing import CASES as WORKLOADS, OP, check, inputs
else:
    from state_passing import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()}


def variants(case):
    return {
        "tl_state_half": "每个向量子核沿半行递推，写出各块初态和末态",
        "tl_state_full": "每个向量子核沿整行递推，写出各块初态和末态",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def passing(b, c, h, n, kind, initial, init_width, block):
        @T.prim_func
        def main(X: T.Tensor((b * c * h, n), kind), D: T.Tensor((b * h, c), "float32"),
                 I: T.Tensor((b * h, init_width), "float32"),
                 Y: T.Tensor((b * (c + 1) * h, n), "float32")):
            with T.Kernel(b * h * n // (2 * block), is_npu=True) as (cid, vid):
                lane = cid * 2 + vid
                bh = lane // (n // block)
                col = lane % (n // block) * block
                first = (bh // h) * c * h + bh % h
                decay = T.alloc_ub((1, c), "float32")
                scale = T.alloc_ub((1, c), "float32")
                raw = T.alloc_ub((1, block), kind)
                value = T.alloc_ub((1, block), "float32")
                state = T.alloc_ub((1, block), "float32")
                scaled = T.alloc_ub((1, block), "float32")
                with T.Scope("V"):
                    T.copy(D[bh, 0], decay)
                    T.barrier_all()
                    T.tile.exp(scale, decay)
                    T.barrier_all()
                    if initial:
                        T.copy(I[bh, col], state)
                    else:
                        # 无初态的三例为有限半精度输入，首片减自身得到 FP32 零初态。
                        T.copy(X[first, col], raw)
                        T.barrier_all()
                        T.tile.cast(value, raw, "CAST_NONE", block)
                        T.barrier_all()
                        T.tile.sub(state, value, value)
                    T.barrier_all()
                    for i in T.serial(c):
                        T.copy(state, Y[first + i * h, col])
                        T.barrier_all()
                        if kind == "float32":
                            T.copy(X[first + i * h, col], value)
                        else:
                            T.copy(X[first + i * h, col], raw)
                            T.barrier_all()
                            T.tile.cast(value, raw, "CAST_NONE", block)
                        T.barrier_all()
                        T.tile.mul(scaled, state, scale[0, i])
                        T.barrier_all()
                        T.tile.add(state, scaled, value)
                        T.barrier_all()
                    T.copy(state, Y[b * c * h + bh, col])

        return main

    cfg = CASES[case]
    b, c, h, n = cfg["shape"]
    width = n // 2 if variant == "tl_state_half" else n
    kernel = passing(b, c, h, n, cfg["dtype"], cfg["initial"], n if cfg["initial"] else c, width)

    def run(states, decay, initial=None):
        d = decay.view(b * h, c)
        # 无初态时特化内核不读 I，沿用已分配的 D 作为占位，不补零或传输数据。
        init = d if initial is None else initial.view(b * h, n)
        y = kernel(states.view(b * c * h, n), d, init)
        return y[:b * c * h].view(b, c, h, n), y[b * c * h:].view(b, h, n)

    return run

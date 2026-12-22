"""SSDStatePassing。所有 GM 偏移及衰减系数都按一维元素索引，沿块序列递推。"""
if __package__:
    from .state_passing import CASES as WORKLOADS, OP, check, inputs
else:
    from state_passing import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()}


def variants(case):
    n = CASES[case]["shape"][-1]
    return {f"tl_linear_{w}": f"按 {w} 个连续通道分片，线性读写，按单头一维向量取衰减系数"
            for w in (min(n // 2, 256), min(n, 512))}


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def passing(b, c, h, n, kind, initial, init_len, block):
        @T.prim_func
        def main(X: T.Tensor((b * c * h * n,), kind), D: T.Tensor((b * h * c,), "float32"),
                 I: T.Tensor((init_len,), "float32"), Y: T.Tensor((b * (c + 1) * h * n,), "float32")):
            with T.Kernel(b * h * n // (2 * block), is_npu=True) as (cid, vid):
                # offset 对应 [B,H,N] 中的连续切片，跨块步长固定为 H*N。
                offset = (cid * 2 + vid) * block
                first = offset // (h * n) * (c * h * n) + offset % (h * n)
                decay = T.alloc_ub((c,), "float32")
                scale = T.alloc_ub((c,), "float32")
                raw = T.alloc_ub((block,), kind)
                value = T.alloc_ub((block,), "float32")
                state = T.alloc_ub((block,), "float32")
                scaled = T.alloc_ub((block,), "float32")
                with T.Scope("V"):
                    T.copy(D[offset // n * c], decay)
                    T.barrier_all()
                    T.tile.exp(scale, decay)
                    T.barrier_all()
                    if initial:
                        T.copy(I[offset], state)
                    else:
                        T.copy(X[first], raw)
                        T.barrier_all()
                        T.tile.cast(value, raw, "CAST_NONE", block)
                        T.barrier_all()
                        T.tile.sub(state, value, value)
                    T.barrier_all()
                    for i in T.serial(c):
                        T.copy(state, Y[first + i * (h * n)])
                        T.barrier_all()
                        if kind == "float32":
                            T.copy(X[first + i * (h * n)], value)
                        else:
                            T.copy(X[first + i * (h * n)], raw)
                            T.barrier_all()
                            T.tile.cast(value, raw, "CAST_NONE", block)
                        T.barrier_all()
                        T.tile.mul(scaled, state, scale[i])
                        T.barrier_all()
                        T.tile.add(state, scaled, value)
                        T.barrier_all()
                    T.copy(state, Y[b * c * h * n + offset])

        return main

    cfg = CASES[case]
    b, c, h, n = cfg["shape"]
    width = int(variant.rsplit("_", 1)[1])
    init_len = b * h * (n if cfg["initial"] else c)
    kernel = passing(b, c, h, n, cfg["dtype"], cfg["initial"], init_len, width)

    def run(states, decay, initial=None):
        d = decay.view(-1)
        init = d if initial is None else initial.view(-1)
        pair = kernel(states.view(-1), d, init)
        size = b * c * h * n
        return pair[:size].view(b, c, h, n), pair[size:].view(b, h, n)

    return run

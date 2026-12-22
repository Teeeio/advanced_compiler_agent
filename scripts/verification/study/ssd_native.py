"""SSDChunkCumsum。分块递推保留 FP32，两个 TileLang 布局转换分别写出步长和前缀。"""
if __package__:
    from .ssd import CASES as WORKLOADS, OP, check, inputs
else:
    from ssd import CASES as WORKLOADS, OP, check, inputs

CASES = {case: dict(cfg, backend="tilelang") for case, cfg in WORKLOADS.items()}


def variants(case):
    return {
        "tl_scan_16": "按 16 个头并行，逐块执行 FP32 softplus 和前缀和，转置并舍入",
        "tl_scan_all": "每个向量子核处理同一块的全部头，FP32 递推后转置并舍入",
    }


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def scan(rows, h, q, width, with_bias):
        @T.prim_func
        def main(X: T.Tensor((rows * h,), "float32"), A: T.Tensor((h,), "float32"),
                 B: T.Tensor((h,), "float32"), Y: T.Tensor((2 * rows * h,), "float32")):
            with T.Kernel(rows * h // (2 * q * width), is_npu=True) as (cid, vid):
                lane = cid * 2 + vid
                first = lane // (h // width) * q
                col = lane % (h // width) * width
                decay = T.alloc_ub((width,), "float32")
                bias = T.alloc_ub((width,), "float32")
                zero = T.alloc_ub((width,), "float32")
                acc = T.alloc_ub((width,), "float32")
                raw = T.alloc_ub((width,), "float32")
                x = T.alloc_ub((width,), "float32")
                pos = T.alloc_ub((width,), "float32")
                mag = T.alloc_ub((width,), "float32")
                neg = T.alloc_ub((width,), "float32")
                exp = T.alloc_ub((width,), "float32")
                shifted = T.alloc_ub((width,), "float32")
                tail = T.alloc_ub((width,), "float32")
                value = T.alloc_ub((width,), "float32")
                delta = T.alloc_ub((width,), "float32")
                with T.Scope("V"):
                    T.copy(A[col], decay)
                    if with_bias:
                        T.copy(B[col], bias)
                    T.barrier_all()
                    T.tile.sub(zero, decay, decay)
                    T.tile.sub(acc, decay, decay)
                    T.barrier_all()
                    for i in T.serial(q):
                        if with_bias:
                            T.copy(X[(first + i) * h + col], raw)
                            T.barrier_all()
                            T.tile.add(x, raw, bias)
                        else:
                            T.copy(X[(first + i) * h + col], x)
                        T.barrier_all()
                        # softplus(x) = max(x, 0) + ln(1 + exp(-abs(x)))，避免正大值溢出。
                        T.tile.max(pos, x, zero)
                        T.tile.abs(mag, x)
                        T.barrier_all()
                        T.tile.sub(neg, zero, mag)
                        T.barrier_all()
                        T.tile.exp(exp, neg)
                        T.barrier_all()
                        T.tile.add(shifted, exp, 1.0)
                        T.barrier_all()
                        T.tile.ln(tail, shifted)
                        T.barrier_all()
                        T.tile.add(value, pos, tail)
                        T.barrier_all()
                        T.tile.mul(delta, value, decay)
                        T.copy(value, Y[(first + i) * h + col])
                        T.barrier_all()
                        T.tile.add(acc, acc, delta)
                        T.barrier_all()
                        T.copy(acc, Y[(rows + first + i) * h + col])
                        T.barrier_all()

        return main

    @tl.jit(out_idx=[-1])
    def layout(b, s, h, kind):
        @T.prim_func
        def main(X: T.Tensor((b * s, h), "float32"), Y: T.Tensor((b * h, s), kind)):
            with T.Kernel(b * s * h // 512, is_npu=True) as (cid, vid):
                lane = cid * 2 + vid
                row = lane // (h // 16) * 16
                col = lane % (h // 16) * 16
                src = T.alloc_ub((16, 16), "float32")
                trans = T.alloc_ub((16, 16), "float32")
                with T.Scope("V"):
                    T.copy(X[row, col], src)
                    T.barrier_all()
                    T.tile.transpose(trans, src)
                    T.barrier_all()
                    if kind == "float32":
                        T.copy(trans, Y[row // s * h + col, row % s])
                    else:
                        dst = T.alloc_ub((16, 16), kind)
                        T.tile.cast(dst, trans, "CAST_RINT", 256)
                        T.barrier_all()
                        T.copy(dst, Y[row // s * h + col, row % s])

        return main

    cfg = CASES[case]
    b, s, h = cfg["shape"]
    q = cfg["chunk_len"]
    prefix = scan(b * s, h, q, 16 if variant == "tl_scan_16" else h, cfg["bias"])
    steps = layout(b, s, h, cfg["dtype"])
    totals = layout(b, s, h, "float32")

    def run(dt, decay, bias=None):
        pair = prefix(dt.view(-1), decay, decay if bias is None else bias).view(-1, h)
        shape = (b, h, s // q, q)
        return steps(pair[:b * s]).view(shape), totals(pair[b * s:]).view(shape)

    return run

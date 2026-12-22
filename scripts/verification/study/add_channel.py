"""TileLang channel broadcast. No expanded bias tensor or CPU-side preprocessing."""
if __package__:
    from .add import CASES as ALL, OP, check, inputs
else:
    from add import CASES as ALL, OP, check, inputs

CASES = {k: dict(v, backend="tilelang") for k, v in ALL.items() if k.startswith("cnn-feat-")}
BLOCKS = {"tl_half_plane": 1568, "tl_full_plane": 3136}


def variants(case):
    return {key: f"每个向量核处理 {width} 个元素，共用同一通道偏置" for key, width in BLOCKS.items()}


def build(case, variant):
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def channel(kind, width):
        @T.prim_func
        def main(A: T.Tensor((4096, 3136), kind), B: T.Tensor((256,), kind),
                 C: T.Tensor((4096, 3136), kind)):
            with T.Kernel(4096 * 3136 // (2 * width), is_npu=True) as (pid, vid):
                i = pid * 2 + vid
                row = i // (3136 // width)
                start = i % (3136 // width) * width
                x = T.alloc_ub((1, width), kind)
                y = T.alloc_ub((1, width), kind)
                bias = T.alloc_ub((16,), kind)
                with T.Scope("V"):
                    T.copy(A[row, start], x)
                    T.copy(B[(row % 256) // 16 * 16], bias)
                    T.barrier_all()
                    if kind == "bfloat16":
                        xf = T.alloc_ub((1, width), "float32")
                        yf = T.alloc_ub((1, width), "float32")
                        bf = T.alloc_ub((16,), "float32")
                        T.tile.cast(xf, x, "CAST_NONE", width)
                        T.tile.cast(bf, bias, "CAST_NONE", 16)
                        T.barrier_all()
                        T.tile.add(yf, xf, bf[row % 16])
                        T.barrier_all()
                        T.tile.cast(y, yf, "CAST_RINT", width)
                    else:
                        T.tile.add(y, x, bias[row % 16])
                    T.barrier_all()
                    T.copy(y, C[row, start])
        return main

    kernel = channel(CASES[case]["dtype"], BLOCKS[variant])
    return lambda x, y: kernel(x.view(4096, 3136), y.view(256)).view_as(x)

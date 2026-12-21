"""910B2C Add study for BF16 operands, with FP32 arithmetic inside UB."""

from math import prod

OP = "AddFwdOp"
CASES = {
    name: dict(shape=a, other_shape=b, dtype="bfloat16", backend="tilelang")
    for name, a, b in (
        ("hidden-state-prefill-bf16", [2048, 4096], [2048, 4096]),
        ("llama-7b-ffn-bf16", [1024, 11008], [1024, 11008]),
        ("linear-bias-bf16", [1024, 4096], [1, 4096]),
    )
}
_BLOCKS = {"tl_fp32_2048": 2048, "tl_fp32_4096": 4096, "tl_fp32_1024": 1024}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x, y = (torch.randn(cfg[key], device="cpu", dtype=torch.bfloat16, generator=gen)
            for key in ("shape", "other_shape"))
    return (x, y), torch.add(x, y)


def variants(case):
    return {name: f"TileLang UB 每片 {width} 元素，BF16 输入升至 FP32 相加，舍入到 BF16"
            for name, width in _BLOCKS.items()}


def _compile(rows, other_rows, block):
    # Expose the DSL names to source inspection only when compiling on the worker.
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def add_promoted(m, n, b_rows, step, width):
        @T.prim_func
        def main(
            A: T.Tensor((m, n), "bfloat16"),
            B: T.Tensor((b_rows, n), "bfloat16"),
            C: T.Tensor((m, n), "bfloat16"),
        ):
            with T.Kernel(m * n // (width * 2), is_npu=True) as (pid, vid):
                r = (pid * 2 + vid) // (n // width)
                j = (pid * 2 + vid) % (n // width) * width
                x = T.alloc_ub((1, width), "bfloat16")
                y = T.alloc_ub((1, width), "bfloat16")
                z = T.alloc_ub((1, width), "bfloat16")
                xf = T.alloc_ub((1, width), "float32")
                yf = T.alloc_ub((1, width), "float32")
                zf = T.alloc_ub((1, width), "float32")
                with T.Scope("V"):
                    T.copy(A[r, j], x)
                    T.copy(B[r * step, j], y)
                    T.barrier_all()
                    T.tile.cast(xf, x, "CAST_NONE", width)
                    T.tile.cast(yf, y, "CAST_NONE", width)
                    T.barrier_all()
                    T.tile.add(zf, xf, yf)
                    T.barrier_all()
                    T.tile.cast(z, zf, "CAST_RINT", width)
                    T.barrier_all()
                    T.copy(z, C[r, j])

        return main

    return add_promoted(rows, 4096, other_rows, int(other_rows != 1), block)


def build(case, variant):
    cfg = CASES[case]
    # Both contiguous FFN inputs view as 2752 complete rows. The bias retains one row.
    rows, other_rows = (prod(cfg[key]) // 4096 for key in ("shape", "other_shape"))
    kernel = _compile(rows, other_rows, _BLOCKS[variant])
    if cfg["shape"][-1] == 4096:
        return kernel
    return lambda x, y: kernel(x.view(rows, 4096), y.view(other_rows, 4096)).view_as(x)


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape or not torch.equal(out, expected):
        raise AssertionError("BF16 Add output differs from CPU in dtype, shape or values")

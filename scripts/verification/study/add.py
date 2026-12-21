"""910B2C Add study. Shapes follow elementwise_binary.yaml, names follow perf/per_case.json."""

from math import prod

OP = "AddFwdOp"
CASES = {
    f"{label}-{suffix}": dict(shape=a, other_shape=b, dtype=dtype, backend=backend)
    for label, a, b, backend in (
        ("hidden-state-prefill", [2048, 4096], [2048, 4096], "tilelang"),
        ("cnn-feat-broadcast", [16, 256, 56, 56], [256, 1, 1], "torch"),
        ("llama-7b-ffn", [1024, 11008], [1024, 11008], "tilelang"),
        ("linear-bias", [1024, 4096], [1, 4096], "tilelang"),
    )
    for suffix, dtype in (("fp16", "float16"), ("bf16", "bfloat16"), ("fp32", "float32"))
}
_BLOCKS = {"tl_ub2048": 2048, "tl_ub4096": 4096, "tl_ub1024": 1024}


def inputs(case, seed):
    import torch

    cfg = CASES[case]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x, y = (torch.randn(cfg[key], device="cpu", dtype=getattr(torch, cfg["dtype"]), generator=gen)
            for key in ("shape", "other_shape"))
    return (x, y), torch.add(x, y)


def variants(case):
    if CASES[case]["backend"] == "torch":
        return {
            "torch_broadcast": "torch 框架对照，直接按通道广播相加",
            "torch_materialize": "torch 框架对照，先展开通道偏置再相加，计入展开和复制",
        }
    return {name: f"TileLang UB 分块，每片 {block} 元素，保留两次同步"
            for name, block in _BLOCKS.items()}


def _compile(rows, other_rows, dtype, block):
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def add(m, n, b_rows, step, kind, width):
        @T.prim_func
        def main(
            A: T.Tensor((m, n), kind),
            B: T.Tensor((b_rows, n), kind),
            C: T.Tensor((m, n), kind),
        ):
            with T.Kernel(m * n // (width * 2), is_npu=True) as (pid, vid):
                r = (pid * 2 + vid) // (n // width)
                j = (pid * 2 + vid) % (n // width) * width
                x = T.alloc_ub((1, width), kind)
                y = T.alloc_ub((1, width), kind)
                z = T.alloc_ub((1, width), kind)
                with T.Scope("V"):
                    T.copy(A[r, j], x)
                    T.copy(B[r * step, j], y)
                    T.barrier_all()
                    T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, j])

        return main

    # The only row broadcast in this kernel is [1,4096]. Its input row is always 0.
    return add(rows, 4096, other_rows, int(other_rows != 1), dtype, block)


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(f"{case}: unknown Add variant {variant}")
    cfg = CASES[case]
    if cfg["backend"] == "torch":
        import torch

        if variant == "torch_broadcast":
            return torch.add
        return lambda x, y: torch.add(x, y.expand_as(x).contiguous())

    # Equal contiguous [1024,11008] inputs both view as [2752,4096] without padding.
    rows, other_rows = (prod(cfg[key]) // 4096 for key in ("shape", "other_shape"))
    kernel = _compile(rows, other_rows, cfg["dtype"], _BLOCKS[variant])
    if cfg["shape"][-1] == 4096:
        return kernel
    return lambda x, y: kernel(x.view(rows, 4096), y.view(other_rows, 4096)).view_as(x)


def check(out, expected):
    import torch

    if out.dtype != expected.dtype or out.shape != expected.shape or not torch.equal(out, expected):
        raise AssertionError("Add output differs from the CPU reference in dtype, shape or values")

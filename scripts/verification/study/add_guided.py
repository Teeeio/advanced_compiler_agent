"""Only the six equal-shape Add workloads covered by published two-shape strategies."""
from math import prod

if __package__:
    from . import add, add_cast
else:
    import add
    import add_cast

OP = add.OP
CASES = {name: meta for name, meta in add.CASES.items() if meta["shape"] == meta["other_shape"]}
check = add.check


def source(case):
    return add_cast if CASES[case]["dtype"] == "bfloat16" else add


def inputs(case, seed):
    return source(case).inputs(case, seed)


def variants(case):
    old = "tl_fp32_4096" if source(case) is add_cast else "tl_ub4096"
    return {old: "上轮同形状和精度已发布的 4096 分块", "tl_flat8192": "完整连续输入展平，分块加倍"}


def proposals(facts, jobs):
    """Resolve structured evidence, never parse or execute a statement as a tuning command."""
    choices = {}
    for fact in facts:
        case = fact["case"]
        if (fact["kind"] != "strategy" or fact["device"] != "Ascend910B2C" or fact["op"] != OP
                or fact["status"] != "published" or case not in CASES):
            continue
        base, candidate = variants(case)
        rows = [jobs[key] for key in fact["evidence"]]
        if (fact["run_id"] in fact["evidence"] and jobs[fact["run_id"]]["case"] == case
                and len({r["case"] for r in rows}) >= 2
                and all(r["op"] == OP and r["case"] in CASES and r["head"] == fact["head"]
                        and r["status"] == "verified" and r["study"]["selected"] == base
                        and r["environment"].startswith("Ascend910B2C ")
                        and CASES[r["case"]]["dtype"] == CASES[case]["dtype"] for r in rows)):
            choices[case] = dict(strategy=fact["id"], baseline=base, candidate=candidate)
    return choices


def build(case, variant):
    old, new = variants(case)
    if variant == old:
        return source(case).build(case, old)
    if variant != new:
        raise ValueError(variant)
    global tl, T
    import tilelang as tl
    import tilelang.language as T

    @tl.jit(out_idx=[-1])
    def flat(rows, width, kind):
        @T.prim_func
        def main(A: T.Tensor((rows, width), kind), B: T.Tensor((rows, width), kind),
                 C: T.Tensor((rows, width), kind)):
            with T.Kernel(rows // 2, is_npu=True) as (pid, vid):
                r = pid * 2 + vid
                x = T.alloc_ub((1, width), kind)
                y = T.alloc_ub((1, width), kind)
                z = T.alloc_ub((1, width), kind)
                with T.Scope("V"):
                    T.copy(A[r, 0], x)
                    T.copy(B[r, 0], y)
                    T.barrier_all()
                    if kind == "bfloat16":
                        a = T.alloc_ub((1, width), "float32")
                        b = T.alloc_ub((1, width), "float32")
                        c = T.alloc_ub((1, width), "float32")
                        T.tile.cast(a, x, "CAST_NONE", width)
                        T.tile.cast(b, y, "CAST_NONE", width)
                        T.barrier_all()
                        T.tile.add(c, a, b)
                        T.barrier_all()
                        T.tile.cast(z, c, "CAST_RINT", width)
                    else:
                        T.tile.add(z, x, y)
                    T.barrier_all()
                    T.copy(z, C[r, 0])
        return main

    cfg = CASES[case]
    rows = prod(cfg["shape"]) // 8192
    kernel = flat(rows, 8192, cfg["dtype"])
    return lambda x, y: kernel(x.view(rows, 8192), y.view(rows, 8192)).view_as(x)

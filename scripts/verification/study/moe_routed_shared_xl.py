"""DS-v3 的八个分组路由与完整共享专家规格，分别返回两个输出。"""

if __package__:
    from .moe_routed_xl import make_inputs, make_build, variants, check
else:
    from moe_routed_xl import make_inputs, make_build, variants, check

OP = "FusedMoESharedExpertFwdOp"
CASES = {
    f"ds-v3-grouped-t{t}-{dtype}": dict(
        shape=[256, 4096, 7168], other_shape=[t, 7168], k=8, shared=2048, scale=2.5,
        groups=8, keep=4, dtype=dtype, backend="torch", large=True, chunks=32,
    )
    for t in (1, 32, 64, 128, 512, 2048, 4096)
    for dtype in (("bfloat16", "float16") if t == 32 else ("bfloat16",))
}


def inputs(case, seed):
    return make_inputs(CASES[case], seed)


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    return make_build(CASES[case], variant)

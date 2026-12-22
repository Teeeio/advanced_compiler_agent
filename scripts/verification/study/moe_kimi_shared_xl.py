"""Kimi K2 共享专家。384 个路由专家和完整共享分支，单次仅保留一套设备权重。"""
if __package__:
    from .moe_routed_xl import make_inputs, make_build, variants, check
else:
    from moe_routed_xl import make_inputs, make_build, variants, check


OP = "FusedMoESharedExpertFwdOp"
CASES = {
    f"kimi-k2-t{t}-bfloat16": dict(
        shape=[384, 4096, 7168], other_shape=[t, 7168], shared=18432, k=8,
        groups=1, keep=1, scale=2.827, dtype="bfloat16", backend="torch", large=True, chunks=48,
    )
    for t in (1, 32, 64, 128, 512, 2048, 4096)
}


def inputs(case, seed):
    return make_inputs(CASES[case], seed)


def build(case, variant):
    if variant not in variants(case):
        raise ValueError(variant)
    return make_build(CASES[case], variant)

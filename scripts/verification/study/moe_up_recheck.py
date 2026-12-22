"""仅补测主机可用内存预检中止的三个上投影用例。沿用原权重和计时协议。"""
if __package__:
    from .moe_grouped_up import OP, CASES as original, build, check, inputs, variants
else:
    from moe_grouped_up import OP, CASES as original, build, check, inputs, variants


CASES = {case: cfg for case, cfg in original.items() if cfg["activation"] is None}

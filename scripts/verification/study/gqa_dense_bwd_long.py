"""Dense S=2048 uses dO first and natural-log LSE."""
from functools import partial

if __package__:
    from . import gqa_bwd_long
    from .gqa_dense_bwd import OP, variants, check
else:
    import gqa_bwd_long
    from gqa_dense_bwd import OP, variants, check

CASES = gqa_bwd_long.CASES
inputs = partial(gqa_bwd_long.inputs, dense=True)
build = partial(gqa_bwd_long.build, dense=True)

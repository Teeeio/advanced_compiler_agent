"""OpenTile runner adapter for MoEGroupedGemmFP8FwdOp.

``factory(op_name, case)`` returns ``{"opentile": Implementation(run)}`` so the
official Ascend runner can load the candidate through
``--implementation-factory opentile_runner:factory``.  ``run(*inputs)`` receives
the case's materialized inputs in manifest order:

    a, a_scale, b, b_scale, layout_metadata

and returns the bf16 output without touching any input.
"""

import torch

_OP = "MoEGroupedGemmFP8FwdOp"
_N_INPUTS = 5


def factory(op_name, case):
    from benchmarks.api import Implementation

    assert op_name == _OP, op_name
    from fp8 import moe_grouped_gemm_fp8 as func

    def run(*inputs):
        if len(inputs) != _N_INPUTS:
            raise ValueError(f"{_OP}: expected {_N_INPUTS} inputs, got {len(inputs)}")
        a, a_scale, b, b_scale, layout_metadata = inputs
        return func(a, a_scale, b, b_scale, layout_metadata)

    return {"opentile": Implementation(run=run)}

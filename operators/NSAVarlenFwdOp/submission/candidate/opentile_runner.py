"""Runner adapter for the OpenTileIR NSAVarlenFwdOp pilot.

``factory(op_name, case)`` returns ``{"opentile": Implementation(run)}`` with
the same contract as the official in-tree binder: ``run(*inputs)`` receives
the case's materialized inputs in manifest signature order and returns ``o``
without touching any input.  The 7 manifest inputs are

    q, k, v, block_indices, block_counts, offsets, token_indices

and the constructor arguments (``is_causal``, ``scale``, ``block_size``) are
read from ``case.arguments``.
"""

import torch

_OP = "NSAVarlenFwdOp"
_N_INPUTS = 7


def factory(op_name, case):
    from benchmarks.api import Implementation

    assert op_name == _OP, op_name
    from nsa_varlen import nsa_varlen

    args = case.arguments
    params = dict(
        is_causal=bool(args.get("is_causal", True)),
        scale=args.get("scale"),
        block_size=int(args.get("block_size", 32)),
    )

    def run(*inputs):
        if len(inputs) != _N_INPUTS:
            raise ValueError(f"{_OP}: expected {_N_INPUTS} inputs, got {len(inputs)}")
        q, k, v, block_indices, block_counts, offsets, token_indices = inputs
        return nsa_varlen(
            q, k, v, block_indices, block_counts, offsets, token_indices,
            **params,
        )

    return {"opentile": Implementation(run=run)}

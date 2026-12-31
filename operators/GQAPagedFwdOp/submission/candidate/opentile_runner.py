"""Runner adapter for the OpenTileIR GQAPagedFwdOp pilot.

``factory(op_name, case)`` returns ``{"opentile": Implementation(run)}`` with the
same contract as the official in-tree binder: ``run(*inputs)`` receives the
case's materialized inputs in manifest signature order and returns ``o``
without touching any input.  The 12 manifest inputs are

    q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
    q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks

with ``None`` in the slots the call omits.  The op's constructor arguments are
read from ``case.arguments``.
"""

import torch

_OP = "GQAPagedFwdOp"
_N_INPUTS = 12


def _dtype(value):
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value))


def factory(op_name, case):
    from benchmarks.api import Implementation

    assert op_name == _OP, op_name
    from gqa_paged import gqa_paged as func

    args = case.arguments
    params = dict(
        is_causal=bool(args.get("is_causal", True)),
        window_size_left=int(args.get("window_size_left", -1)),
        window_size_right=int(args.get("window_size_right", -1)),
        sm_scale=args.get("sm_scale"),
        softcap=args.get("softcap"),
        out_dtype=_dtype(args.get("out_dtype")),
        pos_encoding_mode=args.get("pos_encoding_mode") or "none",
        rotary_dim=args.get("rotary_dim"),
        rope_layout=args.get("rope_layout") or "neox",
    )

    def run(*inputs):
        if len(inputs) != _N_INPUTS:
            raise ValueError(f"{_OP}: expected {_N_INPUTS} inputs, got {len(inputs)}")
        q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q = inputs[:6]
        q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks = inputs[6:]
        return func(
            q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
            q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks,
            **params,
        )

    return {"opentile": Implementation(run=run)}

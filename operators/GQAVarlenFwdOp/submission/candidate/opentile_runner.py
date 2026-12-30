"""Runner adapter for the OpenTileIR GQAVarlenFwdOp pilot.

``factory(op_name, case)`` returns ``{"opentile": Implementation(run)}`` with the
same contract as the official in-tree binder: ``run(*inputs)`` receives the
case's materialized inputs in manifest signature order (11 slots) and returns
``o`` without touching any input:

    q, k, v, cu_seqlens_q, cu_seqlens_kv,
    q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks

with ``None`` in the slots the call omits.  The op's constructor arguments are
read from ``case.arguments``.

The grid's query-block count is sized from the manifest's own ``q_lens``
(``case.workload.seqlens_q``), which the case already carries; this only picks
the launch geometry, the kernel itself reads ``cu_seqlens`` on device.
"""

import torch

_OP = "GQAVarlenFwdOp"
_N_INPUTS = 11


def _dtype(value):
    if value is None or isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value))


def factory(op_name, case):
    from benchmarks.api import Implementation

    assert op_name == _OP, op_name
    from gqa_varlen import gqa_varlen as func

    args = case.arguments
    try:
        q_lens = [int(x) for x in case.workload.seqlens_q]
    except Exception:
        q_lens = None
    # D=512 (gemma4) does not fit the BM=BN=128 tile in UB; shrink the tiles.
    head_dim = int(getattr(case.workload, "dim", 128))
    bm, bn = (32, 64) if head_dim >= 512 else (128, 128)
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
        q_lens=q_lens,
        bm=bm,
        bn=bn,
    )

    def run(*inputs):
        # The workload materializes only the slots its call actually carries
        # (5 for plain, 10 with RoPE/FP8, 11 with sinks); the signature order
        # is fixed, so the omitted slots are the trailing optional ones.
        if len(inputs) > _N_INPUTS:
            raise ValueError(f"{_OP}: expected at most {_N_INPUTS} inputs, got {len(inputs)}")
        inputs = tuple(inputs) + (None,) * (_N_INPUTS - len(inputs))
        q, k, v, cu_q, cu_kv = inputs[:5]
        q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks = inputs[5:]
        return func(
            q, k, v, cu_q, cu_kv,
            q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks,
            **params,
        )

    return {"opentile": Implementation(run=run)}

"""Runner adapter returning the OpenTileIR MLAPagedFwdOp candidate.

The op is functional: it returns ``(o, lse)`` and leaves every input unchanged,
so the official binder's default ``Implementation(run)`` (args = the case's
inputs) is the same contract the in-tree ``tileops`` tag uses.
``kv_lora_rank`` (the value width) / ``is_causal`` / ``sm_scale`` are the op's
constructor arguments and are read from ``case.arguments``; the cache dtype is
taken from the tensor itself.
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "MLAPagedFwdOp", op_name
    from mla_paged import mla_paged as func

    args = case.arguments
    is_causal = bool(args.get("is_causal", True))
    sm_scale = args.get("sm_scale")
    dim_v = int(args.get("kv_lora_rank", 512))

    def run(*inputs):
        q, kv_cache, block_table, cache_seqlens = inputs[:4]
        kv_scale = inputs[4] if len(inputs) > 4 else None
        return func(
            q, kv_cache, block_table, cache_seqlens,
            kv_scale=kv_scale, is_causal=is_causal, sm_scale=sm_scale,
            dim_v=dim_v,
        )

    return {"opentile": Implementation(run=run)}

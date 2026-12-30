"""Runner adapter returning the OpenTileIR MLA cache write candidate (v2).

The op mutates its third input (``kv_cache``) in place and its official binder
times it on a private copy restored before every round (``private_inputs(...,
2)``).  This adapter uses the same helper and returns the private cache, so the
official input-preservation check holds and the clone stays out of the timed
window.  ``fuse_rope`` / ``rope_layout`` are constructor arguments of the op,
read from ``case.arguments``.
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    from benchmarks.baselines import private_inputs
    assert op_name == "MLAKVCacheWriteFwdOp", op_name
    from mla_kv_cache_write import mla_kv_cache_write as func

    args = case.arguments
    fuse_rope = bool(args.get("fuse_rope", False))
    rope_layout = args.get("rope_layout", "neox")

    def run(*inputs):
        func(
            *inputs,
            fuse_rope=fuse_rope,
            rope_layout=rope_layout,
        )
        return inputs[2]

    return {"opentile": private_inputs(run, case.inputs, 2)}

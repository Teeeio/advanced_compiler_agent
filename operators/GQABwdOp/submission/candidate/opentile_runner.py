"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "GQABwdOp", op_name
    from gqa_bwd import gqa_bwd as func
    args = case.arguments
    is_causal = bool(args.get("is_causal", True))
    def run(*inputs):
        return func(*inputs, is_causal=is_causal)
    return {"opentile": Implementation(run=run)}

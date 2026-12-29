"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "TopKMaskFwdOp", op_name
    from top_k_mask import top_k_mask as func
    def run(*inputs):
        return func(inputs[0], inputs[1])
    return {"opentile": Implementation(run=run)}

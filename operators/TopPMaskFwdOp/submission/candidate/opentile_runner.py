"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "TopPMaskFwdOp", op_name
    from TopPMaskFwdOp import top_p_mask as func
    def run(*inputs):
        return func(inputs[0], inputs[1])
    return {"opentile": Implementation(run=run)}

"""Runner adapter returning the OpenTileIR MHCPostFwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "MHCPostFwdOp", op_name
    from MHCPostFwdOp import mhc_post as func
    def run(*inputs):
        return func(inputs[0], inputs[1], inputs[2])
    return {"opentile": Implementation(run=run)}

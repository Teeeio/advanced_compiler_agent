"""Runner adapter returning the OpenTileIR GLARecurrentFwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "GLARecurrentFwdOp", op_name
    from GLARecurrentFwdOp import gla_recurrent as func
    def run(*inputs):
        return func(*inputs)
    return {"opentile": Implementation(run=run)}

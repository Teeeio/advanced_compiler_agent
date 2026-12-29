"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "DeltaNetRecurrentFwdOp", op_name
    from deltanet_recurrent import deltanet_recurrent as func
    def run(*inputs):
        return func(*inputs)
    return {"opentile": Implementation(run=run)}

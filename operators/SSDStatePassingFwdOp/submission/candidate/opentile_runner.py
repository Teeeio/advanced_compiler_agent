"""Runner adapter returning the OpenTileIR SSDStatePassingFwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "SSDStatePassingFwdOp", op_name
    from SSDStatePassingFwdOp import ssd_state_passing as func
    def run(*inputs):
        return func(*inputs)
    return {"opentile": Implementation(run=run)}

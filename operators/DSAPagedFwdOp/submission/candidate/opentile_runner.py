"""Runner adapter returning the OpenTileIR DSAPagedFwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "DSAPagedFwdOp", op_name
    from DSAPagedFwdOp import dsa_paged as func
    sm_scale = getattr(case.workload, "sm_scale", None)
    if sm_scale is None:
        sm_scale = case._call.params.get("sm_scale", None)
    def run(*inputs):
        return func(*inputs, sm_scale=sm_scale)
    return {"opentile": Implementation(run=run)}

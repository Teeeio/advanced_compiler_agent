"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "GemmFwdOp", op_name
    from gemm import gemm as func
    args = case.arguments
    ta = bool(args.get("trans_a", False))
    tb = bool(args.get("trans_b", True))
    def run(*inputs):
        return func(inputs[0], inputs[1], ta, tb)
    return {"opentile": Implementation(run=run)}

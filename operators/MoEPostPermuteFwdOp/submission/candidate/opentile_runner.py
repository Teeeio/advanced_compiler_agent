"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "MoEPostPermuteFwdOp", op_name
    from moe_post_permute import moe_post_permute as func
    args = case.arguments
    out_dtype = args.get("out_dtype")
    epilogue = args.get("epilogue")
    def run(*inputs):
        return func(inputs[0], inputs[1], inputs[2],
                    out_dtype=out_dtype, epilogue=epilogue)
    return {"opentile": Implementation(run=run)}

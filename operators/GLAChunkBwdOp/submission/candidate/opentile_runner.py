"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "GLAChunkBwdOp", op_name
    from gla_chunk_bwd import gla_chunk_bwd as func
    args = case.arguments
    def run(*inputs):
        return func(*inputs, chunk_size=int(args.get("chunk_size", 64)),
                    scale=float(args.get("scale", -1.0)),
                    has_initial_state=bool(args.get("has_initial_state", False)))
    return {"opentile": Implementation(run=run)}

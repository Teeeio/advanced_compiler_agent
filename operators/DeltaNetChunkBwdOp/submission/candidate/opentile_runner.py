"""Runner adapter returning the OpenTileIR DeltaNetChunkBwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "DeltaNetChunkBwdOp", op_name
    from DeltaNetChunkBwdOp import deltanet_chunk_bwd as func
    chunk_size = getattr(case.workload, "chunk_size", 64)
    def run(*inputs):
        return func(*inputs, chunk_size=chunk_size)
    return {"opentile": Implementation(run=run)}

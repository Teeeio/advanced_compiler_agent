"""Runner adapter returning the OpenTileIR DeltaNetChunkFwdOp candidate.

The op is functional: it returns ``(o, S, Aw, Au, w, u)`` and leaves every input
unchanged, so the official binder's default ``Implementation(run)`` (args = the
case's inputs) is the same contract the in-tree ``tileops`` tag uses.
``chunk_size`` is the op's constructor argument and is read from
``case.arguments``; shapes and dtype come from the tensors.
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "DeltaNetChunkFwdOp", op_name
    from deltanet_chunk import deltanet_chunk as func

    chunk_size = int(case.arguments.get("chunk_size", 64))

    def run(*inputs):
        q, k, v, beta = inputs[:4]
        return func(q, k, v, beta, chunk_size=chunk_size)

    return {"opentile": Implementation(run=run)}

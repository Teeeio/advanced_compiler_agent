"""Runner adapter returning the OpenTileIR Mamba2FwdOp candidate.

``mamba2.mamba2_fwd`` is functional and leaves its inputs unchanged, so the
official binder's default contract (run(*case.inputs)) applies.  Inputs are
``(x, dt, A, B, C, dt_bias, initial_states)`` in signature order, with ``None``
where the manifest row omits an optional input.  ``chunk_size`` /
``dt_softplus`` are the op's constructor arguments (``case.arguments``).
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "Mamba2FwdOp", op_name
    from mamba2 import mamba2_fwd

    chunk_size = int(case.arguments.get("chunk_size", 256))
    dt_softplus = bool(case.arguments.get("dt_softplus", True))

    def run(*inputs):
        x, dt, A, B, C, dt_bias, initial_states = inputs
        return mamba2_fwd(
            x, dt, A, B, C,
            dt_bias=dt_bias,
            initial_states=initial_states,
            chunk_size=chunk_size,
            dt_softplus=dt_softplus,
        )

    return {"opentile": Implementation(run=run)}

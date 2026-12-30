"""Runner adapter returning the OpenTileIR SelectiveScanFwdOp candidate.

The op is functional: inputs are the manifest's signature order
``(u, delta, A, B_in, C_in, D_in, z, delta_bias, seq_idx, initial_states)``
with ``None`` where a call omits an optional tensor, and it returns
``(y, final_states)`` without touching the inputs; the official binder's
default ``Implementation(run)`` contract applies.  ``delta_softplus`` is the
op constructor argument, read from ``case.arguments``.
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "SelectiveScanFwdOp", op_name
    from selective_scan import selective_scan as func

    softplus = bool(case.arguments.get("delta_softplus", True))

    def run(*inputs):
        return func(*inputs, delta_softplus=softplus)

    return {"opentile": Implementation(run=run)}

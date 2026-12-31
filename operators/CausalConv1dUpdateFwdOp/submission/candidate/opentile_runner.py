"""Runner adapter returning the OpenTileIR/Triton candidate v2 implementation.

The op updates ``conv_state`` (the third input) in place and its official
reference returns ``(output, conv_state)``.  Like the in-tree binder and the v1
runner, the implementation runs on a private copy of that state, restored
before every round, so the official input-preservation check holds and the copy
stays out of the timed window.  The returned pair is ``(output, state_copy)``.
"""


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "CausalConv1dUpdateFwdOp", op_name
    from causal_conv1d_update import causal_conv1d_update as func

    inputs = case.inputs
    x, weight, conv_state = inputs[0], inputs[1], inputs[2]
    bias = inputs[3] if len(inputs) > 3 else None
    state = conv_state.clone()
    args = (x, weight, state, bias)

    def reset():
        state.copy_(conv_state)

    def run(x_, weight_, state_, bias_=None):
        return func(x_, weight_, state_, bias_), state_

    return {"opentile": Implementation(run=run, args=args, reset=reset)}

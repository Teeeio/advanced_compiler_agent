"""Runner adapter for EngramGateConvFwdOp (AscendNPU-IR snapshot)."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "EngramGateConvFwdOp", op_name
    import tileops, tileops.kernels.sequence_modeling as sm
    cand = __import__("os").path.dirname(__file__) + "/src/tileops"
    tileops.__path__.append(cand)
    sm.__path__.append(cand + "/kernels/sequence_modeling")
    if "EngramGateConvFwdOp" == "EngramGateConvFwdOp":
        from tileops.kernels.sequence_modeling.engram_gate_conv.engram_gate_conv import EngramGateConvFwdKernel as K
    else:
        from tileops.kernels.sequence_modeling.engram_gate_conv_bwd.engram_gate_conv_bwd import EngramGateConvBwdKernel as K
    a = case.arguments
    kern = K(a["M"], a["seq_len"], a["d"], a.get("eps", 1e-6), case.inputs[0].dtype)
    def run(*inputs):
        return kern.forward(*inputs)
    return {"ascendnpuir": Implementation(run=run)}

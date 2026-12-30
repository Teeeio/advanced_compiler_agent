"""Runner adapter returning the OpenTileIR MHADecodePagedWithKVCacheFwdOp candidate."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "MHADecodePagedWithKVCacheFwdOp", op_name
    from MHADecodePagedWithKVCacheFwdOp import mha_decode_paged as func
    page_size = getattr(case.workload, "page_size", 128)
    is_causal = getattr(case.workload, "is_causal", False)
    def run(*inputs):
        return func(*inputs, page_size=page_size, is_causal=is_causal)
    return {"opentile": Implementation(run=run)}

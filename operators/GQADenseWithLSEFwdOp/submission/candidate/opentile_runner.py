"""Runner adapter for GQADenseWithLSEFwdOp."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "GQADenseWithLSEFwdOp", op_name
    from gqa_lse import gqa_dense_with_lse_fwd
    args = case.arguments
    def run(*inputs):
        return gqa_dense_with_lse_fwd(
            *inputs,
            is_causal=bool(args.get("is_causal", False)),
            window_size_left=args.get("window_size_left", -1),
            window_size_right=args.get("window_size_right", -1),
            sm_scale=args.get("sm_scale"),
            softcap=args.get("softcap"),
        )
    return {"opentile": Implementation(run=run)}

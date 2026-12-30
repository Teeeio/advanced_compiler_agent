"""Runner adapter returning the OpenTileIR candidate implementation."""
def factory(op_name, case):
    from benchmarks.api import Implementation
    from benchmarks.baselines import private_inputs
    assert op_name == "PagedKVCacheWriteFwdOp", op_name
    from paged_kv_cache_write import paged_kv_cache_write as func
    def run(k, v, k_pages, v_pages, slots, k_scale, v_scale):
        return func(k, v, k_pages, v_pages, slots, k_scale, v_scale)
    # The op writes k_pages and v_pages in place; hand it private copies that
    # are restored from the case inputs before every round.
    return {"opentile": private_inputs(run, case.inputs, 2, 3)}

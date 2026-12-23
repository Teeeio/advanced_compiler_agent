"""独立留出。只有同版、同精度的两个来源形状已发布策略，才允许试用该候选。"""
if __package__:
    from . import rms_writeback as source
else:
    import rms_writeback as source

OP, inputs, check = source.OP, source.inputs, source.check
variants, build = source.variants, source.build
CASES = {case: cfg for case, cfg in source.rms_native.CASES.items()
         if case.startswith("llama-405b-prefill-")}


def guide(job, strategies, jobs):
    """Only an exact, still-current published cohort can activate the reviewed implementation."""
    dtype = CASES[job["case"]]["dtype"]
    required = {case for case, cfg in source.CASES.items() if cfg["dtype"] == dtype}
    for fact in strategies:
        if (fact["head"] != job["head"] or fact["op"] != OP or fact["pr"] != job["pr"]
                or fact["case"] != "llama-8b-prefill-" + dtype):
            continue
        rows = [jobs[key] for key in fact["evidence"]]
        if {j["case"] for j in rows} == required and all(j["module"] == "rms_writeback" for j in rows):
            return fact["id"]

OP = "AmaxFwdOp"
def cases():
    from benchmarks._cases.reduction import ENTRIES
    from benchmarks.api import Case
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest.plan import entry_plan
    from tileops.manifest.workload import instantiate

    plan = entry_plan(OP, load_manifest()[OP], load_adts(), resolve=False)
    result = {}
    for row in load_workloads(OP):
        for dtype in row["dtype_cases"]:
            call = instantiate(plan, row, dtype)
            result[call.case_id] = Case(call.case_id, call, ENTRIES[OP])
    return result

"""Runner adapter returning the OpenTileIR candidate implementation."""
import inspect


def _workload_kwargs(func, case, provided=None):
    kwargs = dict(provided or {})
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return kwargs
    workload = getattr(case, "workload", None)
    for name, param in params.items():
        if name in kwargs or param.default is inspect.Parameter.empty:
            continue
        if workload is not None and hasattr(workload, name):
            value = getattr(workload, name)
            if not callable(value):
                kwargs[name] = value
    call_params = getattr(getattr(case, "_call", None), "params", {}) or {}
    for name, param in params.items():
        if name in kwargs or param.default is inspect.Parameter.empty:
            continue
        if name in call_params and call_params[name] is not None:
            kwargs[name] = call_params[name]
    return kwargs


def factory(op_name, case):
    from benchmarks.api import Implementation
    assert op_name == "NSATopKVarlenFwdOp", op_name
    from NSATopKVarlenFwdOp import nsa_topk_varlen as func

    def run(*inputs):
        return func(*inputs, **_workload_kwargs(func, case))

    return {"opentile": Implementation(run=run)}

"""Use in the trusted retest runner only. PR review never imports TileOPs or torch."""
import hashlib
import inspect
import json
import re
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stages"))
from check import ALIASES, CASES, active_case_set, development_cases, number, require, seed_for
from precision_rules import REGISTRY, json_params, kind_for, method_for


@cache
def _verify_source(source, module):
    path = module.replace(".", "/") + ".py"
    code = Path(inspect.getfile(sys.modules[module])).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(code).hexdigest() == REGISTRY["sources"][source][path],
            f"{module} 与指定 TileOPs 版本不符，请切换到 {source} 并重启 Python 进程")


def output_specs(rule):
    outputs = rule["outputs"]
    return tuple(outputs.items()) if isinstance(outputs, dict) else tuple(
        (name, rule["params"].get(name)) for name in outputs
    )


def _round11(op, case_set):
    return op == "RoPEFwdOp" and case_set == "rope-round11"


def native_case_gap(op, cid, rule):
    """Check that the selected case has a trusted native comparison contract."""
    case_set = active_case_set(op)
    if _round11(op, case_set) and development_cases(op, case_set).get(cid) == rule:
        return None
    native = CASES[op].get(cid)
    if (native is None or native["params"] != rule["params"]
            or output_specs(native) != output_specs(rule)):
        return f"{op}/{cid} 缺 TileOPs 原生精度适配，待核对输出 {', '.join(rule['outputs'])}"
    return None


def _case_binding(op, case):
    require(__debug__, "TileOPs 原生比较依赖断言，请勿用 python -O")
    case_set = active_case_set(op)
    rules = development_cases(op, case_set)
    cid = case.id
    spec = REGISTRY["operators"][op]
    call = case._call
    require(call.signature.name == ALIASES.get(op, op) and cid in rules,
            f"{op}/{cid} 不在当前团队用例中或运行入口不符")
    rule = rules[cid]
    gap = native_case_gap(op, cid, rule)
    require(gap is None, gap)
    params = json_params(call.tensors | call.params)
    canonical = json.loads(json.dumps(params, allow_nan=False, default=lambda v: {v.kind: v.fields}))
    require(canonical == rule["params"], f"{op}/{cid} 原生参数与团队用例不符")
    method = case.workload.verification
    name = f"{method.__module__}.{method.__qualname__}"
    require(name == method_for(op, rule["params"]), f"{op}/{cid} 比较器不符，实际为 {name}")
    _verify_source(spec["source"], method.__module__)
    _verify_source(spec["source"], "workloads.numerics")
    return case_set, rule, name


def formal_cases(op):
    """Resolve only the active team cases in their configured order."""
    case_set = active_case_set(op)
    rules = development_cases(op, case_set)
    gaps = [gap for cid, rule in rules.items() if (gap := native_case_gap(op, cid, rule))]
    require(not gaps, "\n".join(gaps))
    if _round11(op, case_set):
        from workloads.rope import RoPECall

        # The pinned verifier returns the native Exact policy for every output.
        # Round11's positions and paired Q/K use a caller-provided GPU reference.
        workload = SimpleNamespace()
        workload.verification = MethodType(RoPECall.verification, workload)
        signature = SimpleNamespace(name=op)
        return [
            SimpleNamespace(id=cid, workload=workload,
                            _call=SimpleNamespace(signature=signature, tensors={}, params=deepcopy(rule["params"])))
            for cid, rule in rules.items()
        ]

    from benchmarks.api import cases

    listed = {}
    for case in cases(ALIASES.get(op, op)):
        if case.id in rules:
            require(case.id not in listed, f"{op}/{case.id} 原生用例重复")
            listed[case.id] = case
    missing = [cid for cid in rules if cid not in listed]
    require(not missing, f"{op} 缺原生用例 {', '.join(missing)}")
    return [listed[cid] for cid in rules]


def audit(op):
    """Resolve every active team case without allocating its full inputs or running a kernel."""
    from workloads.device import set_run_device

    set_run_device("meta")
    listed = formal_cases(op)
    for case in listed:
        _case_binding(op, case)
    return {"operator": op, "case_set": active_case_set(op), "cases": len(listed),
            **REGISTRY["operators"][op]}


def _check_slots(cid, kind, slots, specs):
    import torch

    require(len(slots) == len(specs), f"{cid} {kind}数量不符")
    for (name, spec), value in zip(specs, slots):
        if spec is None:
            require(value is None, f"{cid} 可选{kind} {name} 应为 None")
        else:
            require(isinstance(value, torch.Tensor) and list(value.shape) == spec[0]
                    and value.dtype == getattr(torch, spec[1]), f"{cid} {kind} {name} 形状或类型不符")


def _check_round11_inputs(cid, inputs, rule):
    params = rule["params"]
    dtype = params["dtype"]
    table = [[params["max_position_embeddings"], params["rotary_dim"] // 2], dtype]
    specs = (("positions", [params["positions_shape"], params["position_dtype"]]),
             ("query", [params["query_shape"], dtype]),
             ("key", [params["key_shape"], dtype] if params["key_shape"] else None),
             ("cos", table), ("sin", table))
    _check_slots(cid, "Round11 输入", inputs, specs)


def _compare_round(op, case, inputs, actual, gpu, binding, *, repeat, seed, gpu_sha256, run):
    from workloads.numerics import compare_outputs

    case_set, rule, method = binding
    cid = case.id
    evidence = case.workload.verification(*inputs)
    require(evidence.kind == kind_for(op, rule["params"]), f"{cid} 实际比较规则与登记不符")
    if evidence.kind == "partial":
        missing = ", ".join(tuple(rule["outputs"])[evidence.outputs:])
        raise ValueError(f"{cid} 原生参考只覆盖前 {evidence.outputs} 项，待补输出 {missing}")
    require(evidence.kind in ("exact", "custom"), f"{cid} 缺可核对的原生参考")
    result = compare_outputs(actual, gpu, evidence)
    require(result.checked_outputs == result.total_outputs == len(rule["outputs"]) > 0
            and not result.unchecked_reason, f"{cid} GPU 对照没有覆盖全部输出")
    require(number(result.max_abs_err) and result.max_abs_err >= 0, f"{cid} 缺有限的误差诊断")
    probe = getattr(evidence, "probe", None)
    if probe is not None:
        require(callable(run), f"{cid} 还需运行原生分布检查")
        probe(run, inputs)
    return dict(case_id=cid, case_set=case_set, repeat=repeat, seed=seed,
                gpu_sha256=gpu_sha256, method=method,
                kind=evidence.kind, checked_outputs=result.checked_outputs, total_outputs=result.total_outputs,
                max_abs_err=result.max_abs_err, probe_passed=True if probe else None, passed=True)


def compare_round(op, case, inputs, actual, gpu, *, repeat, seed, gpu_sha256, run=None):
    """Run the original verifier on one round. Supply the pre-run inputs and same-device outputs."""
    binding = _case_binding(op, case)
    case_set, rule, _ = binding
    cid = case.id
    require(repeat in (1, 2, 3) and seed == seed_for(op, cid, case_set), f"{cid} 轮次或种子错误")
    require(re.fullmatch("[a-f0-9]{64}", gpu_sha256), f"{cid} 缺 GPU 同输入数据包摘要")
    if _round11(op, case_set):
        _check_round11_inputs(cid, inputs, rule)
        slots = gpu if isinstance(gpu, (list, tuple)) else (gpu,)
        _check_slots(cid, "GPU 参考输出", slots, output_specs(rule))
    return _compare_round(op, case, inputs, actual, gpu, binding, repeat=repeat,
                          seed=seed, gpu_sha256=gpu_sha256, run=run)


def compare_three(op, case, payload, run, *, gpu_sha256):
    """Run the adapter three times on fresh copies of one preloaded GPU reference batch.

    payload contains operator, case_set, case_id, seed, inputs and outputs, already restored
    on the comparison device. run(*inputs) returns all outputs in TileOPs order.
    """
    from torch.utils._pytree import tree_map_only
    import torch

    binding = _case_binding(op, case)
    case_set, rule, _ = binding
    cid = case.id
    require(payload["operator"] == op and payload["case_id"] == cid and payload.get("case_set") == case_set
            and payload["seed"] == seed_for(op, cid, case_set),
            f"{cid} GPU 数据包与本例不符")
    require(re.fullmatch("[a-f0-9]{64}", gpu_sha256), f"{cid} 缺 GPU 同输入数据包摘要")
    require(kind_for(op, rule["params"]) != "partial",
            f"{op} 原生参考不完整，待补输出 {', '.join(tuple(rule['outputs'])[1:])}")
    gpu = payload["outputs"]
    slots = gpu if isinstance(gpu, (list, tuple)) else (gpu,)
    _check_slots(cid, "GPU 参考输出", slots, output_specs(rule))
    inputs = payload["inputs"]
    if _round11(op, case_set):
        _check_round11_inputs(cid, inputs, rule)
    records = []
    for repeat in (1, 2, 3):
        actual = run(*tree_map_only(torch.Tensor, torch.clone, inputs))
        records.append(_compare_round(op, case, inputs, actual, gpu, binding, repeat=repeat,
                                      seed=payload["seed"], gpu_sha256=gpu_sha256, run=run))
        del actual
    return records

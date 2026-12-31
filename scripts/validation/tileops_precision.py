"""Use in the trusted retest runner only. PR review never imports TileOPs or torch."""
import hashlib
import inspect
import json
import re
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stages"))
from check import ALIASES, CASES, number, require, seed_for
from precision_rules import REGISTRY, json_params, kind_for, method_for


@cache
def _verify_source(source, module):
    path = module.replace(".", "/") + ".py"
    code = Path(inspect.getfile(sys.modules[module])).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(code).hexdigest() == REGISTRY["sources"][source][path],
            f"{module} 与指定 TileOPs 版本不符，请切换到 {source} 并重启 Python 进程")


def check_method(op, case):
    spec = REGISTRY["operators"][op]
    require(case._call.signature.name == ALIASES.get(op, op) and case.id in CASES[op],
            f"{op} 用例或运行入口不符")
    method = case.workload.verification
    name = f"{method.__module__}.{method.__qualname__}"
    require(name == method_for(op, CASES[op][case.id]["params"]), f"{op}/{case.id} 比较器不符，实际为 {name}")
    _verify_source(spec["source"], method.__module__)
    _verify_source(spec["source"], "workloads.numerics")
    return name


def audit(op):
    """Resolve every registered call without allocating its full inputs or running a kernel."""
    from benchmarks.api import cases
    from workloads.device import set_run_device

    set_run_device("meta")
    listed = cases(ALIASES.get(op, op))
    require(sorted(c.id for c in listed) == sorted(CASES[op]), f"{op} 官方用例清单变化")
    for case in listed:
        check_method(op, case)
        call = case._call
        params = json_params(call.tensors | call.params)
        canonical = json.loads(json.dumps(params, allow_nan=False, default=lambda v: {v.kind: v.fields}))
        require(canonical == CASES[op][case.id]["params"], f"{op}/{case.id} 参数不符")
    return {"operator": op, "cases": len(listed), **REGISTRY["operators"][op]}


def compare_round(op, case, inputs, actual, gpu, *, repeat, seed, gpu_sha256, run=None):
    """Run the original verifier on one round. Supply the pre-run inputs and same-device outputs."""
    from workloads.numerics import compare_outputs

    require(__debug__, "TileOPs 原生比较依赖断言，请勿用 python -O")
    method = check_method(op, case)
    cid = case.id
    require(repeat in (1, 2, 3) and seed == seed_for(op, cid), f"{cid} 轮次或种子错误")
    require(re.fullmatch("[a-f0-9]{64}", gpu_sha256), f"{cid} 缺 GPU 同输入数据包摘要")
    evidence = case.workload.verification(*inputs)
    rule = CASES[op][cid]
    require(evidence.kind == kind_for(op, rule["params"]), f"{cid} 实际比较规则与登记不符")
    if evidence.kind == "partial":
        missing = ", ".join(rule["outputs"][evidence.outputs:])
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
    return dict(case_id=cid, repeat=repeat, seed=seed, gpu_sha256=gpu_sha256, method=method,
                kind=evidence.kind, checked_outputs=result.checked_outputs, total_outputs=result.total_outputs,
                max_abs_err=result.max_abs_err, probe_passed=True if probe else None, passed=True)


def compare_three(op, case, payload, run, *, gpu_sha256):
    """Run the adapter three times on fresh copies of one preloaded GPU reference batch.

    payload contains operator, case_id, seed, inputs and outputs, already restored
    on the comparison device. run(*inputs) returns all outputs in TileOPs order.
    """
    from torch.utils._pytree import tree_map_only
    import torch

    cid = case.id
    require(payload["operator"] == op and payload["case_id"] == cid and payload["seed"] == seed_for(op, cid),
            f"{cid} GPU 数据包与本例不符")
    rule = CASES[op][cid]
    require(kind_for(op, rule["params"]) != "partial",
            f"{op} 原生参考不完整，待补输出 {', '.join(rule['outputs'][1:])}")
    gpu = payload["outputs"]
    slots = gpu if isinstance(gpu, (list, tuple)) else (gpu,)
    require(len(slots) == len(rule["outputs"]), f"{cid} GPU 参考输出数量不符")
    for name, value in zip(rule["outputs"], slots):
        spec = rule["params"].get(name)
        if spec is None:
            require(value is None, f"{cid} 可选输出 {name} 应为 None")
        else:
            require(isinstance(value, torch.Tensor) and list(value.shape) == spec[0]
                    and value.dtype == getattr(torch, spec[1]), f"{cid} GPU 输出 {name} 形状或类型不符")
    inputs = payload["inputs"]
    records = []
    for repeat in (1, 2, 3):
        actual = run(*tree_map_only(torch.Tensor, torch.clone, inputs))
        records.append(compare_round(op, case, inputs, actual, gpu, repeat=repeat,
                                     seed=payload["seed"], gpu_sha256=gpu_sha256, run=run))
        del actual
    return records

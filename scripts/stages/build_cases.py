"""Rebuild the checked-in worklist offline with PyYAML. No NPU or torch required.

Only run against a reviewed source tree. PR checks load cases.json directly. Two
MLA backward entries exist only in the bundled TileOPs reference. Run that package
in a separate interpreter because both packages use the module name tileops.
"""
import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from precision_rules import json_params

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALIASES = {"DSADenseFwdOp": "DSADecodeWithKVCacheFwdOp", "FP8QuantPerTokenGroupFwdOp": "FP8QuantFwdOp"}
REFERENCE = {"MLADenseBwdOp", "MLAVarlenBwdOp"}
# Observed routed_experts counts. Frozen from R35 at ded0fb14, not from a PR.
FWD_ACTIVE = {
    "qwen3-235b-decode-bfloat16": 128,
    "qwen3-235b-decode-float16": 128,
    "qwen3-235b-prefill-bfloat16": 128,
    "ds-v3-grouped-decode-bfloat16": 173,
    "ds-v3-grouped-prefill-bfloat16": 214,
    "kimi-k2-decode-bfloat16": 168,
    "kimi-k2-prefill-bfloat16": 204,
    "qwen3-30b-decode-b1-bfloat16": 8,
    "qwen3-30b-decode-b32-bfloat16": 111,
    "gpt-oss-120b-decode-bfloat16": 107,
    "gpt-oss-120b-prefill-bfloat16": 128,
    "gpt-oss-20b-prefill-bfloat16": 32,
}


def build(reference):
    src = ROOT / ("TileOPs" if reference else "TileOPs-ascend950") / "src"
    sys.path.insert(0, str(src))
    from tileops.manifest import load_adts, load_manifest
    if reference:
        from tileops.manifest._workload import entry_plan, instantiate
    else:
        from tileops.manifest.workload import entry_plan, instantiate, _point
        from tileops.manifest.expr import evaluate, parse, value_at
        from tileops.perf.formulas import _expert_weight_bytes

    adts = load_adts()
    entries = load_manifest()
    registry = {}
    for path in sorted((ROOT / "operators").glob("*/MANIFEST.yaml")):
        op = path.parent.name
        if (op in REFERENCE) != reference:
            continue
        name = ALIASES.get(op, op)
        entry = entries[name]
        plan = entry_plan(name, entry, adts)
        sig = plan.sig
        cases = registry[op] = {}
        for task in entry["workloads"]:
            for dtype in task.get("dtype_cases", [{}]):
                call = instantiate(plan, task, dtype)
                tensors = call.tensors
                if reference:
                    written = call.written
                else:
                    point = _point(sig, call.params, set(task.get("some", [])))
                    # Same writes as tileops.ops._signature_codegen._written, without importing torch.
                    written = {t.name for t in sig.call_tensors.values() if t.name in tensors and (
                        t.write_only or t.mutated is True or
                        (isinstance(t.mutated, str) and value_at(parse(t.mutated), point) is True))}
                # Verify checks None slots too. A missing optional tensor has no traffic.
                outputs = list(sig.outputs) + sorted(written - {t.alias for t in sig.outputs.values()})
                extra = {}
                if "func" in plan.roofline:
                    # Convert manifest ADT enum literals to the .value view used by MoE formulas.
                    indices = dict(call.indices)
                    for key, value in call.indices.items():
                        if hasattr(value, "fields"):
                            fields = {k: SimpleNamespace(value=v) if isinstance(v, str) else v
                                      for k, v in value.fields.items()}
                            indices[key] = SimpleNamespace(kind=value.kind, **fields)
                    view = replace(call, indices=indices)
                    object.__setattr__(view, "stages", {})
                    flops, moved = plan.roofline["func"](view)
                    if op in ("FusedMoEFwdOp", "FusedMoESharedExpertFwdOp"):
                        # With no subcall the official formula charges top_k, a lower bound.
                        unit = _expert_weight_bytes(view)
                        fixed = moved - call.params["top_k"] * unit
                        if op == "FusedMoEFwdOp":
                            moved = fixed + FWD_ACTIVE[call.case_id] * unit
                        else:
                            moved = None
                            extra = dict(fixed_bytes=fixed, bytes_per_expert=unit)
                else:
                    expr = plan.branch(point).roofline
                    scope = call.indices | {n: n for n in call.specs}
                    functions = {"bytes": call.bytes, "present": call.present}
                    flops = evaluate(expr["flops"], scope, op, functions)
                    if expr["bytes"] is not None:
                        moved = evaluate(expr["bytes"], scope, op, functions)
                    else:
                        reads = [t.name for t in sig.call_tensors.values() if t.name in tensors and not t.write_only]
                        moved = sum(call.bytes(n) for n in reads + outputs if n in tensors)
                if call.case_id in cases or not outputs:
                    raise ValueError(f"Duplicate case or missing output: {op}/{call.case_id}")
                cases[call.case_id] = dict(params=json_params(tensors | call.params), flops=flops,
                                           declared_bytes=moved, outputs=outputs, **extra)
    return registry


def serialize(registry):
    """One line per case, with a separate section per operator for git diffs."""
    sections = []
    for op, cases in sorted(registry.items()):
        rows = []
        for case_id, case in sorted(cases.items()):
            payload = json.dumps(case, sort_keys=True, allow_nan=False, default=lambda v: {v.kind: v.fields})
            rows.append(f"    {json.dumps(case_id)}: {payload}")
        sections.append("  " + json.dumps(op) + ": {\n" + ",\n".join(rows) + "\n  }")
    return ("{\n" + ",\n".join(sections) + "\n}\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reference", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        print(json.dumps(build(True)))
    else:
        cases = build(False)
        cases.update(json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--reference"])))
        path = HERE / "cases.json"
        raw = serialize(cases)
        if args.check:
            if raw != path.read_bytes().replace(b"\r\n", b"\n"):
                raise SystemExit("cases.json differs from the workload manifests")
        else:
            path.write_bytes(raw)
        print(f"{len(cases)} operators, {sum(map(len, cases.values()))} cases")

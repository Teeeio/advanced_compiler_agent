"""Diagnostic only. Run: python -Bu scripts/verification/study/rope_probe.py rope-probe.jsonl

Cross the original single-input RoPE reference's CPU and NPU table generation
with CPU and NPU rotation. Never import the historical operator or write a ledger.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import reference_smoke as smoke
else:
    import reference_smoke as smoke

OP = "RoPEFwdOp"
SEED = 75


def cases(config):
    entries, adts, entry_plan, instantiate, _ = config
    entry = entries[OP]
    plan = entry_plan(OP, entry, adts, resolve=False)
    for row in entry["workloads"]:
        for dtype in row["dtype_cases"]:
            yield instantiate(plan, row, dtype)


def difference(actual, expected, rule=None):
    import torch
    from workloads.numerics import compare_outputs, reference_tolerance

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("diagnostic shape or dtype mismatch")
    result = dict(elements=actual.numel(), unequal=0, max_abs=0.)
    if rule is not None:
        tolerance = rule.tolerance(reference_tolerance(expected.dtype))
        result["outside"] = 0
        try:
            comparison = compare_outputs(actual, expected, rule)
        except AssertionError:
            result["within_tolerance"] = False
        else:
            if comparison.checked_outputs != 1 or comparison.unchecked_reason:
                raise ValueError("reference did not check the full output")
            result["within_tolerance"] = True
    for a, b in zip(actual.flatten().split(1 << 20), expected.flatten().split(1 << 20), strict=True):
        result["unequal"] += int((a != b).sum())
        result["max_abs"] = max(result["max_abs"], float((a.float() - b.float()).abs().max()))
        if rule is not None:
            result["outside"] += int((~torch.isclose(a, b, equal_nan=True, **tolerance)).sum())
    return result


def probe(call, device):
    import torch
    from workloads import rope
    from workloads.numerics import reference_tolerance

    # RoPECall materializes X during construction. Seeding only before gen_inputs
    # misses that draw. Record its fingerprint rather than claiming old inputs.
    torch.random.default_generator.manual_seed(SEED)
    ref = smoke.workload(OP, "rope", call)
    x, = ref.gen_inputs()
    rule = ref.verification(x)
    other = x.to(device)
    seq = x.shape[0] if call.params["input_layout"] == "1d" else x.shape[1]
    rotate = rope.ref_rope_neox if call.params["rope_layout"] == "neox" else rope.ref_rope_non_neox

    def tables(t):
        return rope.rope_frequency_tables(t.size(-1), seq, base=call.params["base"],
                                          dtype=t.dtype, device=t.device)

    host_tables, other_tables = tables(x), tables(other)
    expected = ref.ref_program(x)
    native = ref.ref_program(other)
    same_host = rotate(other, *(t.to(other.device) for t in host_tables))
    if any(t.device != other.device for t in (native, same_host, *other_tables)):
        raise ValueError("rotation or frequency tables on unexpected device")
    native, same_host = native.cpu(), same_host.cpu()
    copied = tuple(t.cpu() for t in other_tables)
    same_other = rotate(x, *copied)
    return dict(
        diagnostic_only=True, op=OP, source=smoke.ASCEND, case=call.case_id,
        seed=SEED, seed_stage="before_workload_constructor", target=other.device.type,
        input_sha256=hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        shape=list(x.shape), dtype=str(x.dtype), tolerance=rule.tolerance(reference_tolerance(x.dtype)),
        cos=difference(copied[0], host_tables[0]), sin=difference(copied[1], host_tables[1]),
        native_vs_cpu=difference(native, expected, rule),
        target_rotate_cpu_tables_vs_cpu=difference(same_host, expected, rule),
        cpu_rotate_target_tables_vs_cpu=difference(same_other, expected, rule),
        target_vs_cpu_rotate_target_tables=difference(native, same_other, rule),
    )


def main(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runner import idle
    if not idle(subprocess.check_output(["npu-smi", "info"], text=True)):
        raise RuntimeError("need one healthy idle 910B2C")
    import torch
    import torch_npu
    if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend910B2C":
        raise RuntimeError("unexpected device")
    cann = torch_npu.utils.get_cann_version(module="CANN")
    if torch.__version__.split("+")[0] != "2.10.0" or torch_npu.__version__ != "2.10.0" or cann != "9.0.0":
        raise RuntimeError("unexpected stack")
    stack = dict(device=torch.npu.get_device_name(0), torch=torch.__version__,
                 torch_npu=torch_npu.__version__, cann=cann)
    with path.open("x", encoding="utf8") as output:
        for call in cases(smoke.setup(smoke.ASCEND, 8)):
            row = probe(call, "npu")
            row["stack"] = stack
            text = json.dumps(row, allow_nan=False)
            print(text, file=output, flush=True)
            print(text, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

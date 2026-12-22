"""Trusted 910B2C search. Rank on one input, then check and time a fresh input."""
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

CHECK_ELEMENTS = 1 << 27


def configure():
    import torch
    import torch_npu
    import tilelang

    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    if torch.npu.device_count() != 1:
        raise RuntimeError("expected exactly one NPU")
    torch.npu.set_device(0)
    device = torch.npu.get_device_name(0)
    cann = torch_npu.utils.get_cann_version(module="CANN")
    env = (f"{platform.machine()} Python={platform.python_version()} torch={torch.__version__} "
           f"torch_npu={torch_npu.__version__} tilelang={tilelang.__version__} devices=1 CANN={cann} "
           "rank=75 check=193 NPU-Event-us warmup=3 ABBAx3")
    print(device, env, flush=True)
    if (device != "Ascend910B2C" or platform.machine() != "x86_64" or cann != "9.0.0"
            or torch.__version__ not in ("2.10.0+cpu", "2.10.0") or torch_npu.__version__ != "2.10.0"
            or tilelang.__version__ != "0.1.4"):
        raise RuntimeError("unexpected device or software")
    return device, env


def interval(fn, args, calls):
    import torch
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    begin.record()
    for _ in range(calls):
        fn(*args)
    end.record()
    torch.npu.synchronize()
    value = round(begin.elapsed_time(end) * 1000 / calls, 3)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid event duration")
    return value


def validate(module, fn, args, inputs, expected):
    import torch
    slot = getattr(module, "OUT_INDEX", None)
    if slot is not None:
        args[slot].fill_(float("nan"))  # Each variant must overwrite the full output.
    out = fn(*args)
    if slot is not None and out is not args[slot]:
        raise ValueError("caller output was not returned")
    multiple = isinstance(expected, tuple)
    if isinstance(out, tuple) != multiple:
        raise ValueError("output structure mismatch")
    outputs, references = (out, expected) if multiple else ((out,), (expected,))
    for value, ref in zip(outputs, references, strict=True):
        if value.device.type != "npu" or value.dtype != ref.dtype or value.shape != ref.shape:
            raise ValueError("device, dtype or shape mismatch")
    module.check(tuple(v.cpu() for v in outputs) if multiple else out.cpu(), expected)
    for i, (actual, original) in enumerate(zip(args, inputs, strict=True)):
        if i == slot or actual is original is None:
            continue
        if actual.shape != original.shape or actual.dtype != original.dtype:
            raise ValueError("input modified")
        if original.dtype == torch.float8_e4m3fn:
            actual, original = actual.view(torch.uint8), original.view(torch.uint8)
        # A Kimi gate tensor alone is 21 GiB. Check every element without another host copy.
        if original.numel() > CHECK_ELEMENTS and original.is_contiguous() and actual.is_contiguous():
            for a, b in zip(actual.view(-1).split(CHECK_ELEMENTS), original.view(-1).split(CHECK_ELEMENTS), strict=True):
                if not torch.equal(a.cpu(), b):
                    raise ValueError("input modified")
        elif not torch.equal(actual.cpu(), original):
            raise ValueError("input modified")


def device_inputs(module, inputs):
    host = getattr(module, "CPU_INPUTS", ())
    return tuple(None if x is None else x.clone() if i in host else x.npu() for i, x in enumerate(inputs))


def search(module, case, row):
    import torch
    info = row["study"]
    inputs, ref = module.inputs(case, 75)
    candidates = list(module.variants(case))
    calls = info["calls"]
    valid = {}
    for variant in candidates:
        try:
            args = device_inputs(module, inputs)
            fn = module.build(case, variant)
            validate(module, fn, args, inputs, ref)
            for _ in range(3):
                fn(*args)
            torch.npu.synchronize()
            valid[variant] = fn
        except Exception as exc:
            info["rejected"][variant] = type(exc).__name__
            print("REJECT", case, variant, str(exc)[:260], flush=True)
            if variant == candidates[0]:
                raise
        finally:
            args = None  # Drop this variant's full device weights before making the next copy.
    if len(valid) < 2:
        raise ValueError("no correct alternative")
    args = device_inputs(module, inputs)
    scores = {v: [] for v in valid}
    for order in (list(valid), list(reversed(valid)), list(valid)):
        for v in order:
            scores[v].append(interval(valid[v], args, calls))
    info["rank_us"] = scores
    winner = min(list(valid)[1:], key=lambda v: median(scores[v]))
    info["candidate"] = winner
    return valid[candidates[0]], valid[winner]


def compare(module, case, row, repeat=False):
    import torch

    meta = module.CASES[case]
    large = meta.get("large", False)
    if large:
        limit = Path("/sys/fs/cgroup/memory.max")
        budget = limit.read_text().strip() if limit.exists() else ""
        if math.prod(meta["shape"]) >= 1 << 32:
            available = next(int(s.split()[1]) * 1024 for s in Path("/proc/meminfo").read_text().splitlines()
                             if s.startswith("MemAvailable:"))
            if budget.isdigit():
                available = min(available, int(budget) - int(limit.with_name("memory.current").read_text()))
            if available < 48 * 1024**3:
                raise RuntimeError("less than 48 GiB available for expert weights")
        elif budget.isdigit() and int(budget) < 22 * 1024**3:
            raise RuntimeError("less than 22 GiB CPU memory for full-size input")
    row["cpu_check"] = "failed"
    base, best = search(module, case, row)
    inputs, ref = module.inputs(case, 193)
    args = device_inputs(module, inputs)
    for fn in (base, best):
        validate(module, fn, args, inputs, ref)
    del inputs, ref
    row["cpu_check"] = "passed"
    for fn in (base, best):
        for _ in range(3):
            fn(*args)
    torch.npu.synchronize()
    samples = ([], [])
    for _ in range(3):
        for i in (0, 1, 1, 0):
            samples[i].append(interval((base, best)[i], args, row["study"]["calls"]))
    row["baseline_samples"], row["candidate_samples"] = samples
    if repeat:
        # Outside the timed region. Reuse the warmed kernels on an unseen input.
        del args
        row["cpu_check"] = "failed"
        inputs, ref = module.inputs(case, 389)
        for fn in (base, best):
            validate(module, fn, device_inputs(module, inputs), inputs, ref)
        row["cpu_check"] = "passed"


def profile_pair(module, case, winner, path):
    """Separate from timing. Keep only kernel aggregates, never raw paths or user data."""
    import torch
    import torch_npu
    from torch_npu import profiler as p
    inputs, _ = module.inputs(case, 193)
    args = device_inputs(module, inputs)
    output = {}
    for key, variant in (("baseline", next(iter(module.variants(case)))), ("candidate", winner)):
        fn = module.build(case, variant)
        fn(*args)
        torch.npu.synchronize()
        folder = Path(str(path) + "-" + key)
        config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                       aic_metrics=p.AiCMetrics.PipeUtilization)
        with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                       on_trace_ready=p.tensorboard_trace_handler(str(folder)),
                       experimental_config=config) as prof:
            fn(*args)
            torch.npu.synchronize()
            prof.step()
        tables = list(folder.rglob("kernel_details.csv")) or list(folder.rglob("op_summary*.csv"))
        if not tables:
            raise RuntimeError("no profiler CSV output")
        with tables[0].open(encoding="utf-8-sig") as fd:
            rows = list(csv.DictReader(fd))
        if not rows:
            raise RuntimeError("no kernel data")
        duration = next(k for k in rows[0] if k.strip().lower() in
                        ("duration(us)", "duration (us)", "task duration(us)", "task duration (us)"))
        times = [float(r[duration]) for r in rows]
        peak = rows[times.index(max(times))]
        metrics = {}
        for k, v in peak.items():
            if k and any(s in k.lower() for s in ("mte2_ratio", "mte3_ratio", "vec_ratio", "mac_ratio")):
                try:
                    value = float(v)
                except (ValueError, TypeError):
                    continue
                if math.isfinite(value):
                    metrics[k] = value
        output[key] = dict(tasks=len(times), sum_us=round(sum(times), 4), longest_us=max(times),
                           op_type=(peak.get("Type") or peak.get("OP Type") or "unknown")[:100],
                           counters=metrics)
    return output


def profiles(plan):
    configure()
    for j in plan:
        path = Path("profile-" + j["module"])
        try:
            record = profile_pair(importlib.import_module(j["module"]), j["case"], j["variant"], path)
            path.with_suffix(".json").write_text(json.dumps(record, allow_nan=False))
            print("PROFILE", j["module"], record, flush=True)
        except Exception as exc:
            print("PROFILE_FAILED", j["module"], type(exc).__name__, str(exc)[:180], flush=True)


def run(jobs, target):
    import torch
    device, env = configure()
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = dict(device=device, environment=env, results=[])
    picked = {}
    for n, j in enumerate(jobs, 1):
        case = j["case"]
        mod = importlib.import_module(j["module"])
        row = {k: j[k] for k in ("id", "head", "sha256")}
        row.update(cpu_check="not_run", baseline_samples=[], candidate_samples=[], error="",
                   study=dict(calls=j["calls"], candidate="", rank_us={}, rejected={}))
        report["results"].append(row)
        print(f'{n}/{len(jobs)}', j["module"], case, flush=True)
        if j["module"] == "ssd" and j["profile"]:
            import toolchain
            row["study"]["sdk"] = toolchain.probe()
        try:
            if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() != j["sha256"]:
                raise ValueError("source mismatch")
            if runner != j["experiment_sha"]:
                raise ValueError("runner mismatch")
            compare(mod, case, row, j.get("repeat", False))
            if j.get("repeat"):
                row["study"]["audit"] = dict(seed=389, runner=runner, postcheck=True)
            if j["profile"]:
                picked[j["module"]] = (row, dict(module=j["module"], case=case, variant=row["study"]["candidate"]))
            print("OK", row["study"]["candidate"], median(row["baseline_samples"]),
                  median(row["candidate_samples"]), flush=True)
        except Exception as exc:
            row["error"] = type(exc).__name__
            row["study"]["stage"] = ("postcheck" if row["baseline_samples"] else
                                     "preflight" if row["cpu_check"] == "not_run" else
                                     "timing" if row["cpu_check"] == "passed" else
                                     "recheck" if row["study"]["candidate"] else "screen")
            print("FAILED", case, row["error"], str(exc)[:250], flush=True)
        if mod.CASES[case].get("large"):
            gc.collect()
            torch.npu.empty_cache()
        target.write_text(json.dumps(report, allow_nan=False))
    if picked:
        plan = [item for _, item in picked.values()]
        try:
            subprocess.run([sys.executable, __file__, json.dumps(plan)], timeout=135, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            print("PROFILE_PROCESS", type(exc).__name__, flush=True)
        for name, (row, _) in picked.items():
            path = Path("profile-" + name + ".json")
            if path.exists():
                row["study"]["profile"] = json.loads(path.read_text())
    target.write_text(json.dumps(report, allow_nan=False))
    print("REPORT", hashlib.sha256(target.read_bytes()).hexdigest(), len(jobs), flush=True)


if __name__ == "__main__":
    profiles(json.loads(sys.argv[1]))

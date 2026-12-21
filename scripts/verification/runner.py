"""Standalone 910B2C pilot for reviewed sources. Append main(jobs) to run."""

import hashlib
import importlib.util
import json
import math
import platform
import re
import sys
import tempfile
from pathlib import Path


CASES = {
    "AddFwdOp": "hidden-state-prefill-fp32",
    "RMSNormFwdOp": "llama-8b-decode-bfloat16",
    "MinPMaskFwdOp": "llama-8b-b1-bfloat16",
}


def idle(info):
    """Only dedicated single-card containers with an explicit idle report are eligible."""
    return (len(re.findall(r"\|\s*\d+\s+910B2C\s*\|\s*OK\s*\|", info)) == 1
            and info.count("No running processes found in NPU") == 1)


def compatible_versions(torch_version, npu_version, tilelang_version, cann):
    return (torch_version in ("2.10.0", "2.10.0+cpu") and npu_version == "2.10.0"
            and tilelang_version == "0.1.4" and cann in ("9.0.0", "unknown"))


def inputs(torch, op):
    torch.manual_seed(75)
    if op == "AddFwdOp":
        x, y = torch.randn(2048, 4096), torch.randn(2048, 4096)
        return x, y, x + y
    if op == "RMSNormFwdOp":
        x = torch.randn(1, 4096).bfloat16()
        y = torch.randn(4096).bfloat16()
        xf = x.float()
        return x, y, (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * y.float()).bfloat16()
    # The workload sets min_p[0] = 1. Keep all tied maxima.
    x = torch.randn(1, 128256).bfloat16()
    y = torch.tensor([1.0], dtype=torch.float32)
    return x, y, x.masked_fill(x < x.amax(-1, keepdim=True), -float("inf"))


def check(torch, op, arms, x, y, ref):
    a, b = x.npu(), y.npu()
    for fn in arms:
        out = fn(a, b)
        if out.device != a.device or out.shape != ref.shape or out.dtype != ref.dtype:
            raise ValueError("wrong output device, shape or dtype")
        actual = out.cpu()
        if op == "RMSNormFwdOp":
            torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.02)
        elif op == "MinPMaskFwdOp":
            if not torch.equal(actual.view(torch.int16), ref.view(torch.int16)):
                raise ValueError("MinP mask or retained bits differ")
        elif not torch.equal(actual, ref):
            raise ValueError("Add output differs")
        if not torch.equal(a.cpu(), x) or not torch.equal(b.cpu(), y):
            raise ValueError("inputs modified")
    return a, b


def run_pair(torch, module, op, row):
    baseline, candidate = module.build()
    arms = baseline, candidate
    x, y, ref = inputs(torch, op)
    row["cpu_check"] = "failed"
    a, b = check(torch, op, arms, x, y, ref)
    if op == "MinPMaskFwdOp":
        # Untimed controls also detect an implementation restricted to the B=1 endpoint.
        probe = x.clone()
        probe[0, :4] = torch.tensor([8., 8., 7., 5.])
        for p in (1.0, 0.0, 0.125):
            ratio = torch.tensor([p], dtype=torch.float32)
            threshold = probe.float().amax(-1) + ratio.log()
            expected = probe.masked_fill(probe.float() < threshold[:, None], -float("inf"))
            check(torch, op, arms, probe, ratio, expected)
    row["cpu_check"] = "passed"
    print(op, "CPU check passed, timing ABBA", file=sys.stderr, flush=True)
    for fn in arms:
        for _ in range(3):
            fn(a, b)
    torch.npu.synchronize()
    samples = ([], [])
    for _ in range(3):
        for index in (0, 1, 1, 0):
            fn = arms[index]
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                fn(a, b)
            stop.record()
            torch.npu.synchronize()
            us = round(start.elapsed_time(stop) * 1000 / 10, 3)
            if not math.isfinite(us) or us <= 0:
                raise ValueError("invalid NPU event duration")
            samples[index].append(us)
    row["baseline_samples"], row["candidate_samples"] = samples


def main(jobs):
    results = []
    device = "unavailable"
    environment = f"{platform.machine()} Python={platform.python_version()}"
    setup_error = ""
    try:
        import torch
        import torch_npu
        import tilelang

        count = torch.npu.device_count()
        environment += (f" torch={torch.__version__} torch_npu={torch_npu.__version__}"
                        f" tilelang={tilelang.__version__} devices={count}")
        if count != 1:
            raise RuntimeError("expected one visible NPU")
        torch.npu.set_device(0)
        device = torch.npu.get_device_name(0)
        try:
            cann = torch_npu.utils.get_cann_version(module="CANN") or "unknown"
        except (AttributeError, RuntimeError, TypeError):
            cann = "unknown"
        environment += f" CANN={cann} seed=75 NPU-Event-us warmup=3 ABBAx3 calls=10"
        if (device != "Ascend910B2C" or platform.machine() != "x86_64"
                or not compatible_versions(torch.__version__, torch_npu.__version__, tilelang.__version__, cann)):
            raise RuntimeError("environment differs from the 910B2C pilot")
        torch.set_num_threads(2)
    except Exception as exc:
        setup_error = f"setup {type(exc).__name__}: {exc}"
    environment = " ".join(environment.split())
    print(device, environment, file=sys.stderr, flush=True)
    for job in jobs:
        row = {key: job[key] for key in ("id", "head", "sha256")}
        row.update(cpu_check="not_run", baseline_samples=[], candidate_samples=[], error="")
        results.append(row)
        print("START", row["id"], job["op"], job["case"], file=sys.stderr, flush=True)
        try:
            if setup_error:
                raise RuntimeError(setup_error)
            op = job["op"]
            if CASES[op] != job["case"]:
                raise ValueError("case mismatch")
            source = job["source"].encode("utf-8")
            if b"\r" in source or hashlib.sha256(source).hexdigest() != row["sha256"]:
                raise ValueError("source SHA256 or LF mismatch")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / (op + ".py")
                path.write_bytes(source)
                spec = importlib.util.spec_from_file_location(op, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[op] = module
                try:
                    spec.loader.exec_module(module)
                    run_pair(torch, module, op, row)
                finally:
                    sys.modules.pop(op, None)
        except (Exception, SystemExit) as exc:
            row["error"] = " ".join(f"{type(exc).__name__}: {exc}".split())[:240]
        print("END", row["id"], row["cpu_check"], row["error"], file=sys.stderr, flush=True)
    report = {"device": device, "environment": environment, "results": results}
    data = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    output = Path("pilot-results.json")
    output.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), output.name, flush=True)

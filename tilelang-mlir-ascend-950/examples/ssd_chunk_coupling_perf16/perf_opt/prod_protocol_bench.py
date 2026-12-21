"""Production-protocol retest: msopprof --launch-count=10 --warm-up=5 (Roofline).

Replicates the current tileops.benchmark.msprof defaults on the frozen baseline
(deployed_baseline.py, sha 256677b3...): child script warms up 5 launches and
runs 10 measured launches; msopprof uses benchmark_profiler_args (Roofline);
per-capture latency = median of the adapter's native duration samples.

Usage (cwd = perf_opt, after `source env.sh`):
  python prod_protocol_bench.py --out profiles/prod_protocol.json --rounds 3
"""
import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

CHILD = '''import importlib.util, sys
import torch
import torch_npu  # noqa: F401
torch.npu.set_device(0)
spec = importlib.util.spec_from_file_location("arm", {path!r})
mod = importlib.util.module_from_spec(spec); sys.modules["arm"] = mod
spec.loader.exec_module(mod)
c, b = torch.load({args!r})
c = c.to("npu"); b = b.to("npu")
fn = mod._launch(*{geom!r})
torch.npu.synchronize()
for _ in range({warm_up}):
    fn(c, b)
torch.npu.synchronize()
for _ in range({launch_count}):
    fn(c, b)
torch.npu.synchronize()
'''


def capture(adapter, module_path, wl, out_root, tag, launch_count, warm_up):
    batch, nc, q, g, n, dtype = bench.WORKLOADS[wl]
    tmp = tempfile.mkdtemp(prefix="ssd16prod_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        c, b = bench.make_inputs(wl)
        torch = __import__("torch")
        torch.save([c, b], args_path)
        del c, b
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(CHILD.format(path=str(module_path), args=args_path,
                                 geom=(batch, nc, g, q, n, dtype),
                                 warm_up=warm_up, launch_count=launch_count))
        out = os.path.join(out_root, tag)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        os.chmod(out, 0o700)
        bench._clean_msprof_tmp()
        cmd = [*adapter.benchmark_profiler_args("main", out, launch_count, warm_up),
               sys.executable, script]
        env = dict(os.environ)
        env["TMPDIR"] = os.environ.get("TMPDIR", "/workspace")
        res = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                             text=True, timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"msopprof failed rc={res.returncode}: {res.stderr[-1500:]}")
        durations_us, op_name, captured = adapter.benchmark_profile_result(out)
        durations_us = sorted(durations_us)
        med = durations_us[len(durations_us) // 2] if durations_us else None
        return {
            "duration_median_us": med,
            "n_samples": len(durations_us),
            "min_us": durations_us[0] if durations_us else None,
            "max_us": durations_us[-1] if durations_us else None,
            "durations_us": durations_us,
            "op_name": op_name,
            "captured_ops": captured,
            "command": cmd,
            "raw_profile_dir": os.path.relpath(out, HERE),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["base=deployed_baseline.py"])
    ap.add_argument("--workloads", default="all")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--launch-count", type=int, default=10)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--out", default="profiles/prod_protocol.json")
    ap.add_argument("--tag", default="prod_protocol")
    ap.add_argument("--task-dir", default=None)
    ap.add_argument("--hardware", default=None)
    ap.add_argument("--toolchain", default=None)
    args = ap.parse_args()

    # platform context (same as bench.py)
    from platform_context import command_platform, using_platform

    platform = command_platform(args, directory=HERE)
    with using_platform(platform.verified()):
        adapter = bench.get_adapter()
        out_root = HERE / "profiles" / args.tag
        out_root.mkdir(parents=True, exist_ok=True)
        workloads = list(bench.TUNE_WORKLOADS) if args.workloads == "all" else args.workloads.split(",")
        arms = []
        for spec in args.arms:
            name, rel = spec.split("=", 1)
            p = Path(rel)
            if not p.is_absolute():
                p = (HERE / p).resolve()
            arms.append((name, p))

        records = []
        for r in range(args.rounds):
            for wl in workloads:
                for name, path in arms:
                    tag = f"r{r}_{wl}_{name}"
                    res = capture(adapter, path, wl, str(out_root), tag,
                                  args.launch_count, args.warm_up)
                    rec = {"round": r, "arm": name, "workload": wl,
                           "artifact": path.name,
                           "artifact_sha256": bench.sha256_file(str(path)),
                           **{k: v for k, v in res.items() if k != "command"},
                           "command": " ".join(res["command"])}
                    records.append(rec)
                    print(json.dumps({k: rec[k] for k in
                                      ("round", "arm", "workload", "duration_median_us",
                                       "n_samples", "min_us", "max_us")}), flush=True)
        summary = {}
        for wl in workloads:
            for name, _ in arms:
                vals = [x["duration_median_us"] for x in records
                        if x["workload"] == wl and x["arm"] == name]
                summary[f"{name}|{wl}"] = {
                    "round_medians_us": vals,
                    "median_of_rounds_us": round(statistics.median(vals), 4),
                }
        out = {"protocol": {"launch_count": args.launch_count,
                            "warm_up": args.warm_up,
                            "aic_metrics": "Roofline",
                            "kernel_name": "main",
                            "statistic": "median of native samples (msprof.py)"},
               "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "records": records, "summary": summary}
        (HERE / args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

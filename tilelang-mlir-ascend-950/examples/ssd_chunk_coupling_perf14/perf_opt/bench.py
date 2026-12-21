"""Interleaved multi-arm msprof driver for SSDChunkCouplingFwdOp (task perf14).

Measurement protocol (task platform ruleset):
  * msopprof command from the platform adapter (``adapter.profiler_args``),
    kernel-only ``Task Duration(us)`` read from ``OpBasicInfo*.csv``;
  * one operator call per capture (``--launch-count=1 --warm-up=0``) matching
    the production report's single-call capture; repeated captures are
    interleaved across arms (rotating order per round) and the per-arm median
    across rounds is the adjudication number;
  * every arm is compiled + launched once in this process before any capture
    so neither compilation nor binary load lands inside the profiler window.

Usage (cwd = perf_opt, after ``source env.sh``):
  python bench.py --task-dir <task_dir> --tag r0_base \
      --workloads mamba2-780m-fp16,mamba2-2p7b-bf16 \
      --arms base=deployed_baseline.py --rounds 3
  python bench.py ... --record-phase baseline --record-round 0 --record-candidate base
"""

import argparse
import csv
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS_DIR = next(
    parent / ".agents" / "tools"
    for parent in HERE.parents
    if (parent / ".agents" / "tools" / "platform_context.py").is_file()
)
sys.path.insert(0, str(TOOLS_DIR))
from platform_context import (  # noqa: E402
    add_platform_args,
    get_adapter,
    get_platform,
    run_with_platform,
)

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

KERNEL_ID = (
    "tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel"
    "::_ssd_chunk_coupling_kernel::main"
)
NOMINAL_BW = 1.6e12

# workload_id -> geometry (batch, num_chunks, chunk_len, n_groups, d_state, dtype)
WORKLOADS = {
    "ssd-chunk-coupling-smoke-float16": (1, 2, 64, 1, 64, "float16"),
    "ssd-chunk-coupling-smoke-bfloat16": (1, 2, 64, 1, 64, "bfloat16"),
    "mamba2-780m-float16": (1, 16, 256, 1, 128, "float16"),
    "mamba2-2p7b-bfloat16": (4, 8, 256, 1, 128, "bfloat16"),
    "mamba2-grouped-prefill-float16": (3, 12, 256, 8, 128, "float16"),
}
TUNE_WORKLOADS = (
    "mamba2-780m-float16",
    "mamba2-2p7b-bfloat16",
    "mamba2-grouped-prefill-float16",
)
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def model_bytes(workload_id):
    b, nc, q, g, n, _dt = WORKLOADS[workload_id]
    panels = b * nc * g
    # C + B read once (2 * Q * N * 2 B) + full Q*Q output written (Q*Q*2 B)
    return panels * (2 * q * n * 2 + q * q * 2)


def load_module(path, tag):
    name = f"ssd14_{tag}_" + hashlib.sha256(path.encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(workload_id, seed=0):
    batch, nc, q, g, n, dtype = WORKLOADS[workload_id]
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, nc * q, g, n)
    c = torch.randn(shape, generator=gen, dtype=torch.float32).to(_DT[dtype])
    b = torch.randn(shape, generator=gen, dtype=torch.float32).to(_DT[dtype])
    return c, b


CHILD = r'''
import importlib.util, os, sys, torch, torch_npu
torch.npu.set_device(0)
path = {path!r}
spec = importlib.util.spec_from_file_location("variant_mod", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
args = torch.load({args!r})
args = [a.to("npu") if isinstance(a, torch.Tensor) else a for a in args]
fn = mod._launch(*{geom!r})
torch.npu.synchronize()
for _ in range({calls}):
    fn(*args)
torch.npu.synchronize()
'''


def _clean_msprof_tmp():
    for path in glob.glob("/tmp/tileops_msprof_*"):
        shutil.rmtree(path, ignore_errors=True)


def _read_op_info(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "**", "OpBasicInfo*.csv"), recursive=True)):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("Op Name") or "").strip()
                raw = (row.get("Task Duration(us)") or "").strip()
                blk = (row.get("Block Dim") or "").strip()
                if name and raw:
                    rows.append({"op": name, "duration_us": float(raw), "block_dim": blk,
                                 "csv": p})
    return rows


def _read_pipe_summary(out):
    """Collect a compact per-pipe summary from PipeUtilization / Roofline CSVs."""
    summary = {}
    for pattern, key in (("PipeUtilization*.csv", "pipe"), ("Roofline*.csv", "roofline")):
        files = sorted(glob.glob(os.path.join(out, "**", pattern), recursive=True))
        if not files:
            continue
        with open(files[0], newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            rows = list(reader)
        summary[key + "_columns"] = cols
        summary[key + "_nrows"] = len(rows)
        # capture mean/max for block-level numeric columns
        agg = {}
        for col in cols:
            vals = []
            for row in rows:
                raw = (row.get(col) or "").strip()
                try:
                    vals.append(float(raw))
                except ValueError:
                    continue
            if vals:
                agg[col] = {"mean": round(statistics.mean(vals), 4),
                            "max": round(max(vals), 4), "n": len(vals)}
        summary[key + "_agg"] = agg
    return summary


def run_capture(adapter, module_path, workload_id, out_root, tag, calls=1,
                launch_count=1, warm_up=0):
    batch, nc, q, g, n, dtype = WORKLOADS[workload_id]
    tmp = tempfile.mkdtemp(prefix="ssd14_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        c, b = make_inputs(workload_id)
        torch.save([c, b], args_path)
        del c, b
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(CHILD.format(path=module_path, args=args_path,
                                 geom=(batch, nc, g, q, n, dtype), calls=calls))
        out = os.path.join(out_root, tag)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        os.chmod(out, 0o700)
        _clean_msprof_tmp()
        cmd = [*adapter.profiler_args("main", out, launch_count, warm_up),
               sys.executable, script]
        env = dict(os.environ)
        env["TMPDIR"] = os.environ.get("TMPDIR", "/workspace")
        res = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                             text=True, timeout=1800)
        log_dir = HERE / "logs" / tag.rsplit("_r", 1)[0]
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / f"{tag}.log", "w") as f:
            f.write("# " + " ".join(cmd) + "\n")
            f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
        if res.returncode != 0:
            raise RuntimeError(
                f"msopprof failed rc={res.returncode}: {res.stderr[-1500:]}"
            )
        rows = _read_op_info(out)
        if not rows:
            raise RuntimeError(f"no OpBasicInfo rows captured under {out}")
        total = sum(r["duration_us"] for r in rows)
        return {
            "duration_us": total,
            "rows": rows,
            "raw_profile_dir": os.path.relpath(out, HERE),
            "pipe": _read_pipe_summary(out),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_record(rec):
    with open(HERE / "perf_records.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(args):
    adapter = get_adapter()
    platform = get_platform()
    evidence = platform.evidence()
    raw_field = adapter.raw_profile_field

    arm_specs = []
    for spec in args.arms:
        name, path = spec.split("=", 1)
        p = Path(path)
        if not p.is_absolute():
            p = (HERE / p).resolve()
        arm_specs.append((name, str(p), sha256_file(str(p))))
    for name, p, h in arm_specs:
        print(f"[ARM] {name} {p} sha256={h}", flush=True)

    workloads = list(TUNE_WORKLOADS) if args.workloads == "all" else args.workloads.split(",")
    for wl in workloads:
        if wl not in WORKLOADS:
            raise SystemExit(f"unknown workload {wl}")

    # Pre-warm: load + compile + one NPU launch for every (arm, workload).
    for name, p, _h in arm_specs:
        mod = load_module(p, name)
        for wl in workloads:
            batch, nc, q, g, n, dtype = WORKLOADS[wl]
            fn = mod._launch(batch, nc, g, q, n, dtype)
            c, b = make_inputs(wl)
            fn(c.to("npu"), b.to("npu"))
            torch.npu.synchronize()

    out_root = HERE / "profiles" / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    samples = {(name, wl): [] for name, _p, _h in arm_specs for wl in workloads}
    captures = []
    n_arms = len(arm_specs)
    for r in range(args.rounds):
        for wi, wl in enumerate(workloads):
            order = [((r + wi) + i) % n_arms for i in range(n_arms)]
            for k in order:
                name, p, _h = arm_specs[k]
                tag = f"w{wi}_{args.tag}_r{r}_k{k}{name}"
                res = run_capture(adapter, p, wl, str(out_root), tag,
                                  calls=args.calls, launch_count=args.launch_count,
                                  warm_up=args.warm_up)
                samples[(name, wl)].append(res["duration_us"])
                captures.append({
                    "arm": name,
                    "workload_id": wl,
                    "round": r,
                    "duration_us": round(res["duration_us"], 3),
                    "rows": res["rows"],
                    "raw_profile_dir": res["raw_profile_dir"],
                })
                print(json.dumps({"round": r, "arm": name, "workload": wl,
                                  "duration_us": round(res["duration_us"], 3),
                                  "block_dim": res["rows"][0].get("block_dim"),
                                  "op": res["rows"][0].get("op")}), flush=True)

    medians = {}
    for (name, wl), vals in samples.items():
        med = statistics.median(vals)
        medians[f"{name}|{wl}"] = med
        mb = model_bytes(wl)
        print(json.dumps({
            "arm": name, "workload": wl,
            "samples_us": [round(v, 3) for v in vals],
            "median_us": round(med, 3),
            "mbu_pct": round(mb / (med * 1e-6) / NOMINAL_BW * 100, 2),
        }), flush=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({
                "tag": args.tag,
                "arms": [{"name": n, "path": p, "sha256": h} for n, p, h in arm_specs],
                "workloads": workloads,
                "samples": {f"{n}|{w}": v for (n, w), v in samples.items()},
                "medians": medians,
                "captures": captures,
            }, f, indent=1)

    if args.record_phase != "none":
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rec_arms = set(x for x in args.record_arms.split(",") if x)
        for name, p, h in arm_specs:
            if rec_arms and name not in rec_arms:
                continue
            for wl in workloads:
                if wl not in TUNE_WORKLOADS:
                    continue
                rec = {
                    **evidence,
                    "round": args.record_round,
                    "candidate_id": (args.record_candidate if n_arms == 1
                                     else f"{args.record_prefix}{name}"),
                    "parent_id": args.record_parent,
                    "kernel_id": KERNEL_ID,
                    "workload_id": wl,
                    "phase": args.record_phase,
                    "artifact_path": os.path.relpath(p, HERE),
                    "artifact_sha256": h,
                    "duration_us": round(medians[f"{name}|{wl}"], 3),
                    "l0_pass": args.record_l0_pass,
                    "samples_us": [round(v, 3) for v in samples[(name, wl)]],
                    raw_field: str(out_root),
                    "timestamp": now,
                }
                append_record(rec)
        print(f"[RECORD] appended {args.record_phase} rows to perf_records.jsonl", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="name=path")
    ap.add_argument("--workloads", default="all")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--calls", type=int, default=1)
    ap.add_argument("--launch-count", type=int, default=1)
    ap.add_argument("--warm-up", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--record-phase", choices=("none", "baseline", "candidate", "merged", "final"),
                    default="none")
    ap.add_argument("--record-round", type=int, default=0)
    ap.add_argument("--record-candidate", default="candidate")
    ap.add_argument("--record-prefix", default="")
    ap.add_argument("--record-parent", default=None)
    ap.add_argument("--record-l0-pass", action="store_true")
    ap.add_argument("--record-arms", default="",
                    help="comma-separated arm names to record (default: all)")
    add_platform_args(ap)
    args = ap.parse_args()
    return run_with_platform(ap, args, run, HERE, verify=True)


if __name__ == "__main__":
    sys.exit(main())

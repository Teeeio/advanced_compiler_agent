"""Compile-only codegen dump + sha256 for the tune factories (perf16).

Adds a 4th check geometry `row_panel_small` (panels=2, outside the 12-27
zero-offload gate) to prove the gate keeps non-offload row-panel shapes
byte-identical to the baseline.

Usage (cwd = perf_opt, after `source env.sh`; device is not needed):
  ASCEND_RT_VISIBLE_DEVICES="" python codegen_check.py \
      --outdir profiles/codegen/r0 \
      base=deployed_baseline.py off8=offload_zh8.py off16=offload_zh16.py ...
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

FACTORIES = (
    ("row_panel", "_ssd_chunk_coupling_kernel_row_panel",
     (1, 16, 1, 256, 128, "float16")),      # mamba2-780m-float16 (gate hit)
    ("row_panel_small", "_ssd_chunk_coupling_kernel_row_panel",
     (1, 2, 1, 256, 128, "float16")),       # panels=2 (outside gate)
    ("persistent", "_ssd_chunk_coupling_kernel_persistent",
     (3, 12, 8, 256, 128, "float16")),      # mamba2-grouped-prefill-float16
    ("half_panel", "_ssd_chunk_coupling_kernel_half_panel",
     (4, 8, 1, 256, 128, "bfloat16")),      # mamba2-2p7b-bfloat16
)

COUNT_PATTERNS = {
    "sync_notify": r"asc_sync_notify",
    "sync_wait": r"asc_sync_wait",
    "intra_arrive": r"asc_sync_intra_arrive",
    "intra_wait": r"asc_sync_intra_wait",
    "asc_lock": r"asc_lock",
    "mmad": r"asc_gemm|mmad",
    "gm2l1": r"asc_copy_gm2l1|nd2nz",
    "gm2l1_calls": r"asc_copy_gm2l1",
    "l0c2ub": r"asc_copy_l0c2ub",
    "l0c2gm": r"asc_copy_l0c2gm|asc_fixpipe",
    "ub2gm": r"asc_copy_ub2gm|ub2gm",
    "simt": r"simt_vf",
    "simd": r"simd",
}


def load_module(path, tag):
    name = f"cg16_{tag}_" + hashlib.sha256(str(path).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def metrics(src):
    out = {k: len(re.findall(p, src)) for k, p in COUNT_PATTERNS.items()}
    vals = [int(v) for v in re.findall(r"asc_sync_intra_(?:arrive|wait)\([^,]+,\s*(\d+)\)", src)]
    out["intra_id_max"] = max(vals) if vals else None
    ev = [int(v) for v in re.findall(r"static_cast<event_t>\((\d+)\)", src)]
    out["event_id_max"] = max(ev) if ev else None
    out["chars"] = len(src)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--only", default="", help="comma list of factory paths")
    ap.add_argument("arms", nargs="+", help="name=path")
    args = ap.parse_args()

    outdir = (HERE / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    only = set(x for x in args.only.split(",") if x)
    report = {}
    for spec in args.arms:
        name, rel = spec.split("=", 1)
        path = Path(rel)
        if not path.is_absolute():
            path = (HERE / path).resolve()
        try:
            mod = load_module(str(path), name)
        except Exception as exc:  # noqa: BLE001
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps({"arm": name, "error": report[name]["error"]}), flush=True)
            continue
        per = {}
        for fname, fn_name, geom in FACTORIES:
            if only and fname not in only:
                continue
            try:
                ker = getattr(mod, fn_name)(*geom)
                src = ker.get_kernel_source()
            except Exception as exc:  # noqa: BLE001
                per[fname] = {"error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps({"arm": name, "path": fname, **per[fname]}), flush=True)
                continue
            sha = hashlib.sha256(src.encode()).hexdigest()
            dump = outdir / f"{name}__{fname}.cce"
            dump.write_text(src, encoding="utf-8")
            per[fname] = {"sha256": sha, **metrics(src), "dump": str(dump)}
            print(json.dumps({"arm": name, "path": fname, **per[fname]}), flush=True)
        report[name] = per
    (outdir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Per-arm pipe summary for a perf16 bench window, splitting main vs helper blocks.

Usage:
  python pipe_summary.py profiles/wl1_probes16.json --panels 16

The window JSON is produced by bench.py; raw profiles live under
profiles/<json-stem>/w0_<tag>_r{r}_k{k}{arm}/.../PipeUtilization.csv.
Blocks with block_id < panels are main blocks; block_id >= panels are helpers.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def parse_capture(path, panels):
    f = glob.glob(os.path.join(path, "**", "PipeUtilization.csv"), recursive=True)
    if not f:
        return None
    rows = list(csv.DictReader(open(f[0])))
    main = {"cube": [], "vec": []}
    helper = {"cube": [], "vec": []}
    for r in rows:
        try:
            bid = int(r.get("block_id", "0"))
        except ValueError:
            continue
        side = "main" if bid < panels else "helper"
        sb = r.get("sub_block_id", "")
        kind = "cube" if sb.startswith("cube") else "vec"
        (main if side == "main" else helper)[kind].append(r)

    def col(rs, name):
        vals = [float(x[name]) for x in rs if x.get(name) not in (None, "", "NA")]
        return vals

    out = {}
    for side, buckets in (("main", main), ("helper", helper)):
        for kind in ("cube", "vec"):
            rs = buckets[kind]
            for key, src in (
                ("time", "aic_time(us)" if kind == "cube" else "aiv_time(us)"),
                ("mte2", "aic_mte2_time(us)"),
                ("fix", "aic_fixpipe_time(us)"),
                ("mte1", "aic_mte1_time(us)"),
                ("cube", "aic_cube_time(us)"),
                ("vec", "aiv_vec_time(us)"),
                ("scalar", "aiv_scalar_time(us)"),
                ("mte3", "aiv_mte3_time(us)"),
            ):
                vals = col(rs, src)
                if vals:
                    out[f"{side}_{kind}_{key}_mean"] = statistics.mean(vals)
                    out[f"{side}_{kind}_{key}_max"] = max(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--panels", type=int, default=16)
    args = ap.parse_args()

    p = Path(args.json_path)
    if not p.is_absolute():
        p = HERE / p
    d = json.loads(p.read_text())
    root = p.parent / p.stem
    # capture dirs: w{wi}_<tag>_r{r}_k{k}{arm}
    tag = p.stem
    samples = {}
    for dd in sorted(os.listdir(root)):
        m = re.match(rf"w0_{re.escape(tag)}_r(\d+)_k(\d+)(\w+)$", dd)
        if not m:
            continue
        r, arm = int(m.group(1)), m.group(3)
        rec = parse_capture(str(root / dd), args.panels)
        if rec:
            samples.setdefault(arm, []).append(rec)

    def keys_of(d):
        return [k for k in d if k.endswith("_mean") or k.endswith("_max")]

    all_keys = []
    for arm in d["arms"]:
        for rec in samples.get(arm["name"], []):
            for k in rec:
                if k not in all_keys:
                    all_keys.append(k)

    print(f"window {p.name} panels={args.panels} rounds={len(samples.get('base', []))}")
    for k in all_keys:
        row = [f"{a['name']}={med([r[k] for r in samples.get(a['name'], []) if k in r]):.3f}"
               for a in d["arms"]]
        print(f"{k:28s} " + "  ".join(row))


if __name__ == "__main__":
    main()

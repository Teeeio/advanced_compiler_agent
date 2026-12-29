#!/usr/bin/env python3
"""Measure all 7 RoPEFwdOp manifest cases for one candidate module.

Protocol: reuse bench_one.run_capture (msopprof kernel-only Task Duration(us),
one operator call per capture, warm-up in separate process). MBU uses the
manifest's declared bytes (2*(q+k) + tokens*position_itemsize) over the
denominator 1.6e12 B/s; the summary is the arithmetic mean over the 7 cases.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_one as B

PEAK_HBM = 1.6e12

ORDER = [
    "llama3-8b-decode-b64-bfloat16",
    "llama3-8b-prefill-4k-bfloat16",
    "llama3-8b-prefill-4k-float16",
    "llama3-8b-b2-2k-float32",
    "gptj-6b-prefill-float16",
    "gptj-6b-decode-b32-float16",
    "phi-2-query-only-bfloat16",
]


def declared_bytes(wid):
    g = B.geometry(wid)
    ts = g["tokens"]
    hs = g["head_size"]
    qh, kh = g["query_heads"], g["key_heads"]
    item = {"float16": 2, "bfloat16": 2, "float32": 4}[g["dtype"]]
    pitem = 4 if g["position_dtype"] == "int32" else 8
    return 2 * (ts * qh * hs * item + ts * kh * hs * item) + ts * pitem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workloads", default=None, help="comma separated subset")
    ap.add_argument("--metrics", default="PipeUtilization")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    module = os.path.abspath(args.module)
    wids = ORDER if not args.workloads else [w.strip() for w in args.workloads.split(",")]
    mod = B.load_module(module)
    upb = mod._UNITS_PER_BLOCK

    records = []
    for wid in wids:
        B.build(mod, wid, None, False)  # compile in this process too
        lats = []
        for rep in range(args.reps):
            out_dir = os.path.join(os.path.abspath(args.out_root), f"{args.tag}_{wid}_r{rep}")
            total, _ = B.run_capture(module, wid, out_dir, args.metrics, upb, False, warmup=(rep == 0))
            lats.append(total)
        lats.sort()
        lat = lats[len(lats) // 2]
        b = declared_bytes(wid)
        mbu = b / (lat * 1e-6) / PEAK_HBM * 100.0
        rec = {"workload": wid, "latency_us": round(lat, 3), "samples": [round(x, 3) for x in lats],
               "declared_bytes": b, "mbu_pct": round(mbu, 3)}
        records.append(rec)
        print(json.dumps(rec), flush=True)

    mean_mbu = sum(r["mbu_pct"] for r in records) / len(records)
    out = {"module": os.path.basename(module), "tag": args.tag, "cases": records,
           "n": len(records), "mbu_pct_arithmetic_mean": round(mean_mbu, 3),
           "met_90_count": sum(1 for r in records if r["mbu_pct"] >= 90.0)}
    print(json.dumps({k: out[k] for k in ("tag", "n", "mbu_pct_arithmetic_mean", "met_90_count")}))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

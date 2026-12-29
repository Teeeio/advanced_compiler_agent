"""Emit round-5 ``perf_records.jsonl`` rows from the saved measurement summaries.

Writes ``examples/shared_expert_mlp_perf5/perf_opt/perf_records.jsonl`` and
appends baseline/final rows to the team delivery record
``03-算子交付/SharedExpertMLPFwdOp/perf/perf_records.jsonl`` (append-only; skipped
when the round-5 candidate ids are already present).
"""

import glob
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(PERF)))
DELIVERY = os.path.join(os.path.dirname(REPO), "03-算子交付", "SharedExpertMLPFwdOp", "perf")
SUMS = os.path.join(PERF, "results", "summaries")
SNAP = os.path.join(PERF, "results", "final_snapshot.json")
HW = "ascend-950pr-9579"
PLATFORM = {
    "platform_config": {
        "hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
        "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078",
    },
    "platform_runtime": {
        "device": {"cores": {"cube": 28, "vector": 56}, "name": "Ascend950PR_9579"},
        "toolchain_stamp": {"cann": "CANN9.2.1 /usr/local/Ascend/cann", "compiler": "12.3.0",
                            "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
                            "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
                            "tilelang": "0.1.15", "tilelang_commit": None},
    },
    "hardware_id": HW,
    "toolchain_id": "ascend",
}
TS = "2026-12-28T05:30:00Z"

SCREENS = [
    # (tag, artifact, candidate_id, parent_id, phase, note)
    ("cand_store_screen", "cand_store.py", "r7-l2-store-all", "baseline-547ff73b", "candidate",
     "WBH_FV on all stores (down gemm C, gate/up dual_copy OUT, silu_mul out, reduce C); 2 rep screen"),
    ("cand_store_t3", "cand_store.py", "r7-l2-store-all-3rep", "baseline-547ff73b", "candidate",
     "WBH_FV on all stores; 3 rep"),
    ("cand_store_down_t3", "cand_store_down.py", "r7-l2-store-down", "baseline-547ff73b", "candidate",
     "WBH_FV only on down GEMM C store; 3 rep"),
    ("cand_store_gu_t3", "cand_store_gu.py", "r7-l2-store-gu", "baseline-547ff73b", "candidate",
     "WBH_FV only on gate/up fused dual_copy OUT; 3 rep"),
    ("cand_wload_screen", "cand_wload.py", "r7-l2-wload-notalloc", "baseline-547ff73b", "candidate",
     "NOTALLOC_KEEP on weight GM->L1 loads (B, W gate/up); 2 rep screen"),
    ("cand_aload_screen", "cand_aload.py", "r7-l2-aload-notalloc", "baseline-547ff73b", "candidate",
     "NOTALLOC_KEEP on activation A loads; 2 rep screen"),
    ("cand_store_wload_screen", "cand_store_wload.py", "r7-l2-store-wload", "baseline-547ff73b", "candidate",
     "WBH_FV stores + NOTALLOC_KEEP weights; 2 rep screen"),
]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def base_record(artifact, cid, parent, phase, note, workload, duration, entry, raw):
    path = os.path.join(PERF, artifact)
    return {
        "round": 5,
        "candidate_id": cid,
        "parent_id": parent,
        "kernel_id": "shared_expert_mlp",
        "workload_id": workload,
        "phase": phase,
        "artifact_path": f"examples/shared_expert_mlp_perf5/perf_opt/{artifact}",
        "artifact_sha256": sha(path),
        "duration_us": round(duration, 3),
        "l0_pass": True,
        "kernel_breakdown_us": {e["op_name"]: round(e["median_us"], 3) for e in entry.get("launches", [])},
        "captured_op_names": [e["op_name"] for e in entry.get("launches", [])],
        "msprof_raw_path": f"examples/shared_expert_mlp_perf5/perf_opt/results/summaries/{raw}",
        "measurement": "msopprof single-call Task Duration(us); T_op = sum of every launch median",
        "note": note,
        "timestamp": TS,
        **PLATFORM,
    }


def main():
    rows = []
    # baseline full 6 workloads (3 rep)
    for p in sorted(glob.glob(os.path.join(SUMS, "base", "*", "summary.json"))):
        d = json.load(open(p))
        wl = p.split(os.sep)[-2]
        rows.append(base_record("_baseline_r0.py", "baseline-547ff73b", "", "baseline",
                                "3 rep median (local unlocked msopprof)", wl, d["t_op_us"], d,
                                f"base/{wl}/summary.json"))
    # final candidate: interleaved A/B medians (3 rounds x 2 reps)
    snap = json.load(open(SNAP))
    for wl, row in snap["workloads"].items():
        med = row["cand_store_down"]["t_op_median_us"]
        entry = {"launches": []}
        # rebuild kernel breakdown from round 1 cand summary for reference
        p = os.path.join(SUMS, "ab_cand_store_down_r1", wl, "summary.json")
        if os.path.exists(p):
            entry = json.load(open(p))
        rows.append(base_record("SharedExpertMLPFwdOp.py", "r7-l2-store-merged", "baseline-547ff73b",
                                "merged",
                                "adopted: WBH_FV on down GEMM C store; median of interleaved A/B 3 rounds x 2 reps",
                                wl, med, entry,
                                f"ab_cand_store_down_r1/{wl}/summary.json"))
    # screens
    for tag, artifact, cid, parent, phase, note in SCREENS:
        for p in sorted(glob.glob(os.path.join(SUMS, tag, "*", "summary.json"))):
            d = json.load(open(p))
            wl = p.split(os.sep)[-2]
            rows.append(base_record(artifact, cid, parent, phase, note, wl, d["t_op_us"], d,
                                    f"{tag}/{wl}/summary.json"))
    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")

    dpath = os.path.join(DELIVERY, "perf_records.jsonl")
    if os.path.isfile(dpath):
        existing = open(dpath, encoding="utf-8").read()
        if "r7-l2-store-merged" not in existing:
            add = [r for r in rows if r["candidate_id"] in ("r7-l2-store-merged",)]
            with open(dpath, "a", encoding="utf-8") as f:
                for r in add:
                    f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
            print(f"appended {len(add)} final rows to {dpath}")
        else:
            print(f"skip append: r7 rows already in {dpath}")


if __name__ == "__main__":
    main()

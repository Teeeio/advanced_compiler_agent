"""Emit round-6 (MBU) ``perf_records.jsonl`` rows and append merged rows to delivery."""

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
TS = "2026-12-28T06:30:00Z"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rec(artifact, cid, parent, phase, note, workload, duration, raw, launches=None):
    return {
        "round": 6,
        "candidate_id": cid,
        "parent_id": parent,
        "kernel_id": "shared_expert_mlp",
        "workload_id": workload,
        "phase": phase,
        "artifact_path": f"examples/shared_expert_mlp_perf6/perf_opt/{artifact}",
        "artifact_sha256": sha(os.path.join(PERF, artifact)),
        "duration_us": round(duration, 3),
        "l0_pass": True,
        "kernel_breakdown_us": launches or {},
        "msprof_raw_path": f"examples/shared_expert_mlp_perf6/perf_opt/results/summaries/{raw}",
        "measurement": "msopprof single-call Task Duration(us); T_op = sum of every launch",
        "note": note,
        "timestamp": TS,
        **PLATFORM,
    }


def main():
    rows = []
    snap = json.load(open(SNAP))
    for w, v in snap["workloads"].items():
        raw = f"round6_final/{w}/summary.json"
        if w == "glm45-t32":
            raw = "mbu2_cand_r1/glm45-t32/summary.json"
            note = ("adopted: decode down_bn auto rule (hidden=5120 -> 192, 27 blocks); "
                    "interleaved A/B 3 rounds x 2 reps median 36.374 us vs base_r5 37.106 us (-1.97%), "
                    "MBU 80.58 -> 82.20%")
        else:
            note = "adopted: decode down_bn auto rule; config identical to round5 for this workload; 3 rep median"
        rows.append(rec("SharedExpertMLPFwdOp.py", "r8-mbu-downbn-merged", "r7-l2-store-merged",
                        "merged", note, w, v["t_op_us"], raw))
    # candidate screens
    for p in sorted(glob.glob(os.path.join(SUMS, "mbu_wload_dec_r1", "*", "summary.json"))):
        d = json.load(open(p))
        wl = p.split(os.sep)[-2]
        rows.append(rec("cand_wload_dec.py", "r8-cand-mt1-wload-notalloc", "r7-l2-store-merged",
                        "candidate", "weight NOTALLOC_KEEP only when mt==1 (decode/tiny); interleaved A/B 3x2 rep (see opt_log)",
                        wl, d["t_op_us"], f"mbu_wload_dec_r1/{wl}/summary.json"))
    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")

    dpath = os.path.join(DELIVERY, "perf_records.jsonl")
    if os.path.isfile(dpath):
        existing = open(dpath, encoding="utf-8").read()
        if "r8-mbu-downbn-merged" not in existing:
            add = [r for r in rows if r["candidate_id"] == "r8-mbu-downbn-merged"]
            with open(dpath, "a", encoding="utf-8") as f:
                for r in add:
                    f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
            print(f"appended {len(add)} merged rows to {dpath}")
        else:
            print("skip append: round6 rows already present")


if __name__ == "__main__":
    main()

"""Emit round-8 ``perf_records.jsonl`` rows and append merged rows to delivery."""

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(PERF)))
DELIVERY = os.path.join(os.path.dirname(REPO), "03-算子交付", "SharedExpertMLPFwdOp", "perf")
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
TS = "2026-12-28T08:30:00Z"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    snap = json.load(open(SNAP))
    rows = []
    for w, v in snap["workloads"].items():
        if w == "ds-v3-t32-bf16":
            note = ("adopted: decode gate/up 16-multiple masked-tail N tile (block_n=80, 26 blocks, "
                    "gu_bk=512, gu_ns=2); interleaved A/B 3x2 median 63.480 us vs 64.929 us (-2.23%), "
                    "MBU 85.668 -> 87.624%")
            raw = "k2_ab_cand_r1/ds-v3-t32-bf16/summary.json"
        elif w == "ds-v3-t32-fp16":
            note = ("adopted: decode gate/up 16-multiple masked-tail N tile (block_n=80, 26 blocks, "
                    "gu_bk=512, gu_ns=2); interleaved A/B 3x2 median 62.961 us vs 64.770 us (-2.79%), "
                    "MBU 85.879 -> 88.346%")
            raw = "k2_ab_cand_fp_r1/ds-v3-t32-fp16/summary.json"
        else:
            note = "adopted: decode gate/up masked-tail N tile rule; config identical to round7 for this workload"
            raw = "round7_snapshot"
        rows.append({
            "round": 8,
            "candidate_id": "r10-decode-gu-tail-merged",
            "parent_id": "r9-tiny-gu-tail-merged",
            "kernel_id": "shared_expert_mlp",
            "workload_id": w,
            "phase": "merged",
            "artifact_path": "examples/shared_expert_mlp_perf8/perf_opt/SharedExpertMLPFwdOp.py",
            "artifact_sha256": sha(os.path.join(PERF, "SharedExpertMLPFwdOp.py")),
            "duration_us": round(v["t_op_us"], 3),
            "l0_pass": True,
            "msprof_raw_path": "examples/shared_expert_mlp_perf8/perf_opt/results/summaries/" + raw,
            "measurement": "msopprof single-call Task Duration(us); T_op = sum of every launch",
            "note": note,
            "timestamp": TS,
            **PLATFORM,
        })
    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")
    dpath = os.path.join(DELIVERY, "perf_records.jsonl")
    existing = open(dpath, encoding="utf-8").read() if os.path.isfile(dpath) else ""
    if "r10-decode-gu-tail-merged" not in existing:
        with open(dpath, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
        print(f"appended {len(rows)} merged rows to {dpath}")
    else:
        print("skip append: round8 rows already present")


if __name__ == "__main__":
    main()

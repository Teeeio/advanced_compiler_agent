"""Emit round-11 perf_records rows and append merged rows to delivery."""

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
TS = "2026-12-28T09:30:00Z"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    snap = json.load(open(SNAP))
    rows = []
    for w, v in snap["workloads"].items():
        if w == "kimi-k2-t1":
            note = ("adopted: _build_silu_mul picks smallest VL-multiple bn with mt*ceil(N/bn)<=56 "
                    "(kimi-k2-t1 bn 256->384, 72->48 blocks one wave); interleaved A/B 3x2 median "
                    "517.618 us vs 518.883 us (-0.24%); silu_mul kernel 3.72->2.91 us (-22%), "
                    "MBU 95.488 -> 95.721%")
            raw = "r11_silu_ab_cand_r1/kimi-k2-t1/summary.json"
        else:
            note = "adopted: silu_mul bn rule; config identical to round8 for this workload"
            raw = "round8_snapshot"
        rows.append({
            "round": 11,
            "candidate_id": "r11-silu-bn-merged",
            "parent_id": "r10-decode-gu-tail-merged",
            "kernel_id": "shared_expert_mlp",
            "workload_id": w,
            "phase": "merged",
            "artifact_path": "examples/shared_expert_mlp_perf11/perf_opt/SharedExpertMLPFwdOp.py",
            "artifact_sha256": sha(os.path.join(PERF, "SharedExpertMLPFwdOp.py")),
            "duration_us": round(v["t_op_us"], 3),
            "l0_pass": True,
            "msprof_raw_path": "examples/shared_expert_mlp_perf11/perf_opt/results/summaries/" + raw,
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
    if "r11-silu-bn-merged" not in existing:
        with open(dpath, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
        print(f"appended {len(rows)} merged rows to {dpath}")
    else:
        print("skip append: round11 rows already present")


if __name__ == "__main__":
    main()

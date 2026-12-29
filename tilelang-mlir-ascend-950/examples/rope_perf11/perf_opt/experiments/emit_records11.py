"""Emit the round-11 ``perf_records.jsonl`` rows from the saved measurement JSONs.

One line per (candidate, workload), same field contract as round 10
(``examples/rope_perf10/perf_opt/experiments/emit_records10.py``).  Writes the
round-11 task file ``perf_opt/perf_records.jsonl`` and appends the baseline/final
rows to the team delivery record ``03-算子交付/RoPEFwdOp/perf/perf_records.jsonl``
(append-only; skipped when those round-11 candidate ids are already present).

    python perf_opt/experiments/emit_records11.py
"""

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)
REPO = os.path.dirname(os.path.dirname(TASK))
DELIVERY = os.path.join(os.path.dirname(REPO), "03-算子交付", "RoPEFwdOp", "perf")
RESULTS = os.path.join(PERF, "results")

KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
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
TS = "2026-12-28T03:00:00Z"

# (results file, artifact in perf_opt/, candidate_id, phase, round, parent_id, l0_detail, l0_pass)
ARMS = [
    ("base.json", "RoPEFwdOp_baseline.py", "baseline-9d97a054", "baseline", 0, None,
     "round-10 delivered artifact (L0 13/13 + L1 7/7 + L2 3/3 + boundary 11/11); round-11 re-measured",
     True),
    ("cand_l2.json", "cand_l2.py", "r11-cand-l2", "candidate", 1, "baseline-9d97a054",
     "L0 13/13", True),
    ("store_only.json", "cand_store_only.py", "r11-store-only", "candidate", 1, "baseline-9d97a054",
     "not run", None),
    ("load_only.json", "cand_load_only.py", "r11-load-only", "candidate", 1, "baseline-9d97a054",
     "not run", None),
    ("final_v1.json", "cand_final_v1.py", "r11-final-v1", "candidate", 2, "baseline-9d97a054",
     "not run", None),
    ("final_v2.json", "cand_final_v2.py", "r11-final-v2", "candidate", 2, "baseline-9d97a054",
     "L0 13/13 + L1 7/7 + L2 3/3 + boundary 11/11 (--level all)", True),
    ("final_snapshot.json", "RoPEFwdOp.py", "r11-final-04a2cddb", "final", 3, "baseline-9d97a054",
     "L0 13/13 + L1 7/7 + L2 3/3 + boundary 11/11 (--level all, identical bytes to final_v2)", True),
]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rec(arm, artifact, candidate_id, phase, round_n, parent_id, l0_detail, l0_pass,
        workload_id, duration, samples, mbu_pct, result_file, mean_mbu):
    path = os.path.join(PERF, artifact)
    return {
        "artifact_path": artifact,
        "artifact_sha256": sha(path),
        "candidate_id": candidate_id,
        "duration_us": round(duration, 3),
        "hardware_id": HW,
        "kernel_id": KERNEL_ID,
        "l0_detail": l0_detail,
        "l0_pass": l0_pass,
        "msprof_raw_path": f"examples/rope_perf11/perf_opt/results/{result_file}",
        "note": (
            "msopprof single-call Task Duration(us) median; "
            f"samples={samples}; MBU={mbu_pct:.3f}% (declared_bytes/latency/1.6e12); "
            f"7-case arithmetic mean MBU={mean_mbu:.3f}%"
        ),
        "parent_id": parent_id,
        "phase": phase,
        "round": round_n,
        "timestamp": TS,
        "workload_id": workload_id,
        "toolchain_id": "ascend",
        **PLATFORM,
    }


def main():
    rows = []
    for fn, artifact, cid, phase, rnd, parent, l0d, l0p in ARMS:
        d = json.load(open(os.path.join(RESULTS, fn)))
        mean_mbu = d["mbu_pct_arithmetic_mean"]
        for c in d["cases"]:
            rows.append(rec(artifact, artifact, cid, phase, rnd, parent, l0d, l0p,
                            c["workload"], c["latency_us"], c["samples"],
                            c["mbu_pct"], fn, mean_mbu))
    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")

    # append the round-11 baseline + final rows to the delivery record (append-only)
    dpath = os.path.join(DELIVERY, "perf_records.jsonl")
    if os.path.isfile(dpath):
        existing = open(dpath, encoding="utf-8").read()
        new = [r for r in rows
               if r["candidate_id"] in ("baseline-9d97a054", "r11-final-04a2cddb")
               and r["candidate_id"] == "r11-final-04a2cddb"
               or (r["candidate_id"] == "baseline-9d97a054" and "r11" not in existing)]
        # only append if this round's final ids are absent
        if "r11-final-04a2cddb" not in existing:
            add = [r for r in rows if r["candidate_id"] in ("r11-final-04a2cddb",)]
            with open(dpath, "a", encoding="utf-8") as f:
                for r in add:
                    f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
            print(f"appended {len(add)} final rows to {dpath}")
        else:
            print(f"skip append: r11-final rows already in {dpath}")


if __name__ == "__main__":
    main()

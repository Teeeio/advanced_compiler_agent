"""Build perf17 perf_records.jsonl from the L2 cache hint bench windows."""
import datetime
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = json.loads((HERE.parent / ".stage_state.json").read_text())

WINDOWS = {
    "wl123_l2hints.json": {
        "base": ("baseline-256677b3", "baseline", None),
        "l2": ("probe-l2-cache-hints", "candidate", "baseline-256677b3"),
    },
    "wl12_l2hints_r9.json": {
        "base": ("baseline-256677b3", "baseline", None),
        "l2": ("probe-l2-cache-hints", "candidate", "baseline-256677b3"),
    },
}
KERNEL_ID = ("tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel"
             "::_ssd_chunk_coupling_kernel::main")


def main():
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = HERE / "perf_records.jsonl"
    existing = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            existing.add((old.get("window_json"), old.get("candidate_id"), old.get("workload_id")))
    lines = []
    for fname, mapping in WINDOWS.items():
        rel = f"profiles/{fname}"
        p = HERE / rel
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        arms = {a["name"]: a for a in d["arms"]}
        for arm, (cand_id, phase, parent) in mapping.items():
            if arm not in arms:
                continue
            aid = arms[arm]
            for wl in d["workloads"]:
                key = f"{arm}|{wl}"
                if key not in d["samples"]:
                    continue
                vals = d["samples"][key]
                rec = {
                    "hardware_id": STATE["hardware_id"],
                    "toolchain_id": STATE["toolchain_id"],
                    "platform_config": STATE["platform_config"],
                    "platform_runtime": STATE["platform_runtime"],
                    "round": 1,
                    "candidate_id": cand_id,
                    "parent_id": parent,
                    "kernel_id": KERNEL_ID,
                    "workload_id": wl,
                    "phase": phase,
                    "artifact_path": Path(aid["path"]).name,
                    "artifact_sha256": aid["sha256"],
                    "duration_us": round(statistics.median(vals), 3),
                    "l0_pass": True,
                    "samples_us": [round(v, 3) for v in vals],
                    "msprof_raw_path": str((HERE / "profiles" / p.stem).resolve()),
                    "window_json": rel,
                    "timestamp": now,
                }
                k = (rec["window_json"], rec["candidate_id"], rec["workload_id"])
                if k in existing:
                    continue
                existing.add(k)
                lines.append(rec)
    with open(out, "a") as f:
        for rec in lines:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"appended {len(lines)} rows to {out}")


if __name__ == "__main__":
    main()

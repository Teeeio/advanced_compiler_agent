"""Build perf15 perf_records.jsonl from the two same-window bench JSONs.

Records follow the perf14 schema (append-only). l0_pass is true for all arms
because probe1/2/3b/4/5 all passed the field-internal L0 gate (--level all).
"""
import datetime
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = json.loads((HERE.parent / ".stage_state.json").read_text())

WINDOWS = [
    ("profiles/wl1_probes14.json", {
        "base": ("baseline-256677b3", "baseline", None, []),
        "p1": ("probe1-row-zh16", "candidate", "baseline-256677b3", ["p1"]),
        "p4": ("probe4-780m-28block-halfband", "candidate", "baseline-256677b3", ["p4"]),
    }),
    ("profiles/wl23_probes235.json", {
        "base": ("baseline-256677b3", "baseline", None, []),
        "p2": ("probe2-persist-zh32", "candidate", "baseline-256677b3", ["p2"]),
        "p5": ("probe5-persist-l1-double-slot", "candidate", "baseline-256677b3", ["p5"]),
        "p3b": ("probe3b-half-light-l1-slots", "candidate", "baseline-256677b3", ["p3b"]),
    }),
    ("profiles/wl2_probes3b_r7.json", {
        "base": ("baseline-256677b3", "baseline", None, []),
        "p3b": ("probe3b-half-light-l1-slots", "candidate", "baseline-256677b3", ["p3b"]),
        "p2": ("probe2-persist-zh32", "candidate", "baseline-256677b3", ["p2"]),
    }),
    ("profiles/wl3_probes25_r5.json", {
        "base": ("baseline-256677b3", "baseline", None, []),
        "p2": ("probe2-persist-zh32", "candidate", "baseline-256677b3", ["p2"]),
        "p5": ("probe5-persist-l1-double-slot", "candidate", "baseline-256677b3", ["p5"]),
        "p3b": ("probe3b-half-light-l1-slots", "candidate", "baseline-256677b3", ["p3b"]),
    }),
]
KERNEL_ID = ("tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel"
             "::_ssd_chunk_coupling_kernel::main")


def main():
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = []
    for rel, mapping in WINDOWS:
        p = HERE / rel
        if not p.exists():
            print(f"skip missing {rel}")
            continue
        d = json.loads(p.read_text())
        arms = {a["name"]: a for a in d["arms"]}
        samples = d["samples"]
        for arm, (cand_id, phase, parent, _) in mapping.items():
            if arm not in arms:
                continue
            aid = arms[arm]
            for wl in d["workloads"]:
                key = f"{arm}|{wl}"
                if key not in samples:
                    continue
                vals = samples[key]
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
                lines.append(rec)
    out = HERE / "perf_records.jsonl"
    existing = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            existing.add((old.get("window_json"), old.get("candidate_id"), old.get("workload_id")))
    lines = [r for r in lines
             if (r.get("window_json"), r.get("candidate_id"), r.get("workload_id")) not in existing]
    with open(out, "a") as f:
        for rec in lines:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"appended {len(lines)} rows to {out}")


if __name__ == "__main__":
    main()

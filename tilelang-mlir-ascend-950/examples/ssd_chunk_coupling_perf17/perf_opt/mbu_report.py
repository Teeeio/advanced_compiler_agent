"""Compute MBU per workload and equal-weight arithmetic mean from a bench JSON.

MBU definition (per user): declared bytes / 1.6 TB/s / measured device busy time
* 100%. Declared bytes come from the operator contract / manifest workloads:
  780m 4,194,304 B; 2p7b 8,388,608 B; grouped 75,497,472 B.
"""
import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECLARED_BYTES = {
    "mamba2-780m-float16": 4_194_304,
    "mamba2-2p7b-bfloat16": 8_388_608,
    "mamba2-grouped-prefill-float16": 75_497_472,
}
NOMINAL_BW = 1.6e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    args = ap.parse_args()
    p = Path(args.json_path)
    if not p.is_absolute():
        p = HERE / p
    d = json.loads(p.read_text())
    arms = [a["name"] for a in d["arms"]]
    report = {}
    for wl in d["workloads"]:
        bts = DECLARED_BYTES[wl]
        ideal_us = bts / NOMINAL_BW * 1e6
        for arm in arms:
            vals = d["samples"][f"{arm}|{wl}"]
            med = statistics.median(vals)
            mbu = ideal_us / med * 100.0
            report.setdefault(arm, {})[wl] = {
                "samples_us": vals,
                "median_us": round(med, 4),
                "mbu_percent": round(mbu, 2),
                "ideal_us": round(ideal_us, 4),
            }
    print(json.dumps({"window": p.name, "arms": arms, "report": report}, ensure_ascii=False, indent=1))
    print("\n=== summary ===")
    for arm in arms:
        rows = report[arm]
        meds = [rows[wl]["median_us"] for wl in d["workloads"]]
        mbus = [rows[wl]["mbu_percent"] for wl in d["workloads"]]
        total_ideal = sum(DECLARED_BYTES[wl] / NOMINAL_BW * 1e6 for wl in d["workloads"])
        weighted = total_ideal / sum(meds) * 100.0
        print(f"{arm:6s}: medians={meds}  MBU%={mbus}  arith_mean_MBU={sum(mbus)/len(mbus):.2f}%  weighted_MBU={weighted:.2f}%  mean_time={sum(meds)/len(meds):.3f}us")


if __name__ == "__main__":
    main()

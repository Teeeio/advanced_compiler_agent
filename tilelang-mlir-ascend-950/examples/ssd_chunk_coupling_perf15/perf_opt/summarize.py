"""Summarize a perf15 bench JSON: per arm/workload samples, median, delta, paired sign."""
import json
import statistics
import sys


def main(path, base="base", cand=None):
    d = json.load(open(path))
    print("===", path, "===")
    for line in d.get("arms", []):
        print("arm", line["name"], line["sha256"][:12], line["path"])
    samples = d["samples"]
    workloads = d["workloads"]
    arms = [a["name"] for a in d["arms"]]
    cands = [cand] if cand else [a for a in arms if a != base]
    for wl in workloads:
        b = samples.get(f"{base}|{wl}")
        if b is None:
            continue
        bmed = statistics.median(b)
        print(f"\nworkload {wl}")
        print(f"  {base:>4}: median={bmed:.3f} samples={b}")
        for c in cands:
            v = samples.get(f"{c}|{wl}")
            if v is None:
                continue
            cmed = statistics.median(v)
            delta = (cmed - bmed) / bmed * 100
            pairs = list(zip(b, v))
            same_dir = sum(1 for (x, y) in pairs if (y - x) * (cmed - bmed) > 0)
            print(f"  {c:>4}: median={cmed:.3f} delta={delta:+.2f}% "
                  f"paired_same_dir={same_dir}/{len(pairs)} samples={v}")


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:]))

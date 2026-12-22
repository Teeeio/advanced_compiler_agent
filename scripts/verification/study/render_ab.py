"""Build a standalone comparison from published evidence. No device or service is needed."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

STUDY = Path(__file__).resolve().parents[3] / "reports/verification/910b2c-study"
AB = STUDY / "agent-ab"


def samples():
    runs = {}
    for path in STUDY.glob("*/cases.csv"):
        for r in csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()):
            runs[r["head"], r["op"], r["case"]] = r
    rows = []
    for row in csv.DictReader((STUDY / "repeat-audit/comparison.csv").read_text(encoding="utf-8-sig").splitlines()):
        for side in ("previous", "repeat"):
            key = side + "_"
            r = runs[row[key+"head"], row["op"], row["case"]]
            assert r["sha256"] == row["sha256"] and r["calls"] == row["calls"]
            assert r["status"] == "verified" and r["selected"] == row[key+"selected"]
            row["shape"] = r["shape"]
            for arm in ("baseline", "candidate"):
                times = json.loads(r[arm+"_samples"])
                assert len(times) == 6 and r[arm] == row[key+arm]
                assert abs(median(times) - float(row[key+arm+"_us"])) < 0.00051
                row[key+arm+"_samples"] = times
            wins = sum(b < a for a, b in zip(row[key+"baseline_samples"], row[key+"candidate_samples"]))
            assert wins == int(row[key+"wins"])
        rows.append(row)
    return rows


def render(output):
    raw = (AB / "device.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == "e9c70689e3a803966583bb4350ad49c7ee75de7d97ed1f9703afa7516f9bb611"
    device = json.loads(raw)
    replay = (AB / "controller.json").read_text(encoding="utf8")
    control = json.loads(replay)
    rows = samples()
    real = control["real"]
    assert len(rows) == real["total"] == real["same_decisions"] == 105
    assert len({(r["op"], r["case"]) for r in rows}) == len(rows)
    assert sum(r["outcome"] == "选型改变" for r in rows) == 5
    assert all(r["experiment_sha"] == device["runners"]["new"] and r["repeat_head"] == device["new"] for r in rows)
    assert [t["version"] for t in device["timings"]] == ["old", "new", "new", "old"] * 3
    assert all(t["cpu"] == "passed" for t in device["timings"])
    medians = {}
    kernels = {}
    for version in ("old", "new"):
        assert device[version] == control["versions"][version]
        assert sum(r["repeat_selected"] == r["repeat_candidate"] for r in rows) == real[version]["adopted"]
        runs = [t for t in device["timings"] if t["version"] == version]
        medians[version] = median(t["ms"] for t in runs)
        kernels[version] = {arm: median(x for t in runs for x in t[arm]) for arm in ("baseline", "candidate")}
    data = json.dumps(dict(device=raw.decode(), control=replay, rows=rows, medians=medians, kernels=kernels),
                      ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("agent_ab.html").read_text(encoding="utf8")
    output.write_text(template.replace("@@DATA@@", data.replace("<", r"\u003c")), encoding="utf8")
    print(f"{len(rows)} cases, {medians['old']:.4f} -> {medians['new']:.4f} ms, {output}")


if __name__ == "__main__":
    render(Path(sys.argv[1]))

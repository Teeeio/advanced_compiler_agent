"""Opt-in Stage 4 whole-operator planning and non-regression checks.

Use the same evidence format for replay and live trials. A replay has no
authority to advance statectl without runner-bound source and plan hashes.
"""

import argparse
import hashlib
import inspect
import itertools
import json
import math
import re
import statistics
from pathlib import Path

from optimizer_feedback import positive
from operator_plan import plan

FEATURES = ("priority", "routes", "npu")
RELATIVE = Path("perf_opt/profiles/operator")


def measured_artifact(kernel, trial_file=None, selected=()):
    """Called by the trusted runner with the Python callable it actually invokes."""
    path = Path(inspect.getfile(inspect.unwrap(kernel)))
    result = {"artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if trial_file is not None:
        result.update(
            plan_sha256=hashlib.sha256(Path(trial_file).read_bytes()).hexdigest(),
            selected_ideas=list(selected),
        )
    return result


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read_run(folder, operators):
    """Validate the original environment.json + results.jsonl, never the summary."""
    meta = json.loads((folder / "environment.json").read_bytes())
    source = meta.pop("source_sha256")
    binding = {
        k: meta.pop(k, None)
        for k in ("artifact_sha256", "plan_sha256", "selected_ideas")
    }
    if not all(
        re.fullmatch("[a-f0-9]{64}", x) for x in (source, meta["script_sha256"])
    ):
        raise ValueError("invalid source or benchmark digest")
    if (
        meta["metric"] != "mean_device_busy_union_ms"
        or not meta["device"]
        or not meta["protocol"]
    ):
        raise ValueError("expected a device busy-union run")
    if type(meta["repeats"]) is not int or meta["repeats"] <= 0:
        raise ValueError("invalid repeat count")
    expected = set()
    for op, spec in operators.items():
        metric = spec["metric"]
        ids = spec["cases"]
        if metric not in ("mbu", "mfu") or not positive(meta[metric + "_peak"]):
            raise ValueError(f"{op}: invalid metric or peak")
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{op}: need unique manifest cases")
        expected.update((op, c) for c in ids)
    selected = meta.pop("selected")
    if (
        not expected
        or len(selected) != len(expected)
        or set(map(tuple, selected)) != expected
    ):
        raise ValueError("benchmark selection differs from frozen manifest")
    rows = []
    for line in (folder / "results.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        op, cid = key = (r["op"], r["case_id"])
        if key not in expected:
            raise ValueError(f"unexpected or duplicate result: {key}")
        expected.remove(key)
        if r["status"] != "measured":
            raise ValueError(f"{key}: failed or skipped")
        c = r["correctness"]
        if not (
            type(c["checked_outputs"]) is int
            and c["checked_outputs"] == c["total_outputs"] > 0
            and not c["unchecked_reason"]
        ):
            raise ValueError(f"{key}: incomplete correctness")
        times = r["samples_ms"]
        if (
            len(times) != meta["repeats"]
            or not all(map(positive, times))
            or [s["latency_ms"] for s in r["records"]] != times
            or not math.isclose(statistics.mean(times), r["latency_ms"])
        ):
            raise ValueError(f"{key}: inconsistent sampling windows")
        metric = operators[op]["metric"]
        work = r["declared_bytes" if metric == "mbu" else "flops"]
        if not positive(work):
            raise ValueError(f"{key}: invalid work")
        us = statistics.mean(times) * 1000
        score = 1e8 * work / meta[metric + "_peak"] / us
        if not math.isclose(score, r[metric + "_pct"]):
            raise ValueError(f"{key}: score disagrees with samples")
        path = r.get("backend", "unknown")
        if path == "unknown":
            path = (
                "+".join(x["function"] for x in r.get("warmup_launches", []))
                or "unknown"
            )
        identity = digest(
            [
                r["params"],
                r["seed"],
                r.get("active_experts"),
                r["declared_bytes"],
                r["flops"],
                c["total_outputs"],
            ]
        )
        rows.append(
            dict(op=op, case_id=cid, score=score, us=us, path=path, identity=identity)
        )
    if expected:
        raise ValueError(f"missing results: {sorted(expected)}")
    return dict(
        device=meta["device"],
        environment=digest(meta),
        source=source,
        rows=rows,
        **binding,
    )


def prepare(spec, folder, features):
    if (
        not isinstance(spec["model"], str)
        or not spec["model"].strip()
        or type(spec["budget"]) is not int
        or spec["budget"] < 1
    ):
        raise ValueError("declare model and candidate budget")
    limit = spec["max_slowdown_pct"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
        raise ValueError("invalid per-case slowdown limit")
    base = read_run(folder, spec["operators"])
    ranked = plan(base["rows"], spec["ideas"], set(features))
    eligible = [
        r["id"]
        for r in ranked
        if not any(c["kind"] == "over_capacity" for c in r.get("checks", []))
    ]
    return dict(
        spec=spec,
        features=sorted(set(features)),
        baseline=base,
        ranked=ranked,
        scheduled=eligible[: spec["budget"]],
    )


def compare(before, after, max_slowdown_pct):
    """Each operator has equal-weight cases. Never offset losses across operators."""
    by_key = {(r["op"], r["case_id"]): r for r in after}
    groups = {}
    reasons = []
    for old in before:
        op, cid = old["op"], old["case_id"]
        new = by_key[op, cid]
        if old["identity"] != new["identity"]:
            raise ValueError(f"{op}/{cid}: changed inputs, work or correctness scope")
        slowdown = 100 * (new["us"] / old["us"] - 1)
        if slowdown > max_slowdown_pct + 1e-9:
            reasons.append(f"{op}/{cid}: case slowdown {slowdown:.3f}%")
        groups.setdefault(op, []).append(
            dict(
                case_id=cid,
                base=old["score"],
                score=new["score"],
                base_us=old["us"],
                us=new["us"],
                slowdown_pct=slowdown,
                paths=[old["path"], new["path"]],
            )
        )
    summary = {}
    for op, rows in groups.items():
        m = {
            k: statistics.mean(r[k] for r in rows)
            for k in ("base", "score", "base_us", "us")
        }
        m["gain_pp"] = m["score"] - m["base"]
        if m["gain_pp"] < 0:
            reasons.append(f"{op}: mean utilization declined")
        if m["us"] > m["base_us"]:
            reasons.append(f"{op}: mean device time increased")
        for row in rows:
            row["contribution_pp"] = (row["score"] - row["base"]) / len(rows)
        summary[op] = dict(**m, cases=rows)
    return dict(operators=summary, reasons=reasons)


def review(trial, folder, *, binding=None):
    spec = trial["spec"]
    old = trial["baseline"]
    new = read_run(folder, spec["operators"])
    if old["environment"] != new["environment"]:
        raise ValueError("device, toolchain, protocol or benchmark changed")
    outcome = compare(old["rows"], new["rows"], spec["max_slowdown_pct"])
    reasons = outcome["reasons"]
    if binding:
        if (new["plan_sha256"], new["artifact_sha256"]) != binding:
            raise ValueError(
                "measured plan or loaded kernel differs from final artifact"
            )
        selected = new["selected_ideas"]
        if (
            not isinstance(selected, list)
            or len(selected) != len(set(selected))
            or not set(selected) <= set(trial["scheduled"])
        ):
            raise ValueError("candidate outside the frozen schedule")
        retained = old["artifact_sha256"] == new["artifact_sha256"]
        if retained != (old["source"] == new["source"]) or retained != (not selected):
            raise ValueError("inconsistent baseline reuse or missing selected ideas")
        if "routes" in trial["features"]:
            paths = {(r["op"], r["case_id"]): r["path"] for r in new["rows"]}
            for idea in spec["ideas"]:
                if idea["id"] in selected:
                    for case in idea["cases"]:
                        key = case["op"], case["case_id"]
                        if paths[key] == "unknown" or paths[key] != case.get(
                            "path", paths[key]
                        ):
                            reasons.append(f"{key}: expected route not observed")
    decision = "hold" if reasons else "no_regression"
    if not reasons and old["source"] == new["source"]:
        decision = "baseline"
    return dict(
        decision=decision, baseline=old["source"], candidate=new["source"], **outcome
    )


def write_plan(value, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, allow_nan=False, ensure_ascii=False)
    return dict(
        plan_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        scheduled=value["scheduled"],
        ranked=value["ranked"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    init = modes.add_parser("prepare")
    for sub in (init, modes.add_parser("matrix")):
        sub.add_argument("spec", type=Path)
        sub.add_argument("baseline", type=Path)
        sub.add_argument("output", type=Path)
    init.add_argument("--features", nargs="*", choices=FEATURES, default=[])
    replay = modes.add_parser("replay")
    replay.add_argument("trial", type=Path)
    replay.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.mode in ("matrix", "prepare"):
        spec = json.loads(args.spec.read_bytes())
        if args.mode == "matrix":
            plans = {}
            for enabled in itertools.product((False, True), repeat=len(FEATURES)):
                names = list(itertools.compress(FEATURES, enabled))
                plans["-".join(names) or "control"] = prepare(
                    spec, args.baseline, names
                )
            args.output.mkdir(parents=True, exist_ok=False)
            result = {
                arm: write_plan(value, args.output / arm / RELATIVE / "plan.json")
                for arm, value in plans.items()
            }
        else:
            result = write_plan(
                prepare(spec, args.baseline, args.features), args.output
            )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    result = review(json.loads(args.trial.read_bytes()), args.candidate)
    print(
        json.dumps(
            dict(mode="historical_replay", **result),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(result["decision"] == "hold")


if __name__ == "__main__":
    raise SystemExit(main())

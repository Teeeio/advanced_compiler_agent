"""Replay PR #29 offline. Input directory needs pr29.json, snapshot27.json and snapshot29.json."""
import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REPO = Path(__file__).resolve().parents[3]
REVS = {"old": "cad3b16422fd37a560b141b17dd9a8a335be9506",
        "new": "bdbab5ab01dcba09e825edaf6f8b2edb934a2fee"}
FAULTS = {"missing_audit": "缺少计时后复核记录", "wrong_seed": "第三种子从 389 改为 193",
          "wrong_runner": "执行器摘要不匹配", "postcheck_false": "仅将复核标记改为失败",
          "short_timing": "候选少一个计时样本", "cpu_failed": "CPU 对照失败"}
DEVICE_SHA = "38c577ba1664984be1b51e5b6ccffba86c8ba059f53c4dac5d3e3b7991564a69"


def device_digest(report):
    # Restore integer-looking duration values converted by the JS inbox.
    raw = deepcopy(report)
    for r in raw["results"]:
        for key in ("baseline_samples", "candidate_samples"):
            r[key] = list(map(float, r[key]))
        study = r["study"]
        for key, times in study["rank_us"].items():
            study["rank_us"][key] = list(map(float, times))
        for arm in study.get("profile", {}).values():
            for key in ("sum_us", "longest_us"):
                arm[key] = float(arm[key])
            arm["counters"] = {k: float(v) for k, v in arm["counters"].items()}
    return sha256(json.dumps(raw).encode()).hexdigest()


def run(version, folder, logs):
    from study import control
    raw = json.loads((logs / "pr29.json").read_bytes())
    before = json.loads((logs / "snapshot27.json").read_bytes())
    after = json.loads((logs / "snapshot29.json").read_bytes())
    assert device_digest(raw) == DEVICE_SHA
    assert before["jobs"] == after["jobs"][:len(before["jobs"])]
    history = {j["id"]: j for j in before["jobs"] if j["protocol"] == control.PROTOCOL}
    expected = {j["id"]: j for j in after["jobs"] if j["pr"] == 29}
    assert len(expected) == len(raw["results"]) == 105 and len(history) == 917
    assert {r["id"] for r in raw["results"]} == expected.keys()
    updated, = {j["updated"] for j in expected.values()}
    runner = sha256((folder / "study/experiment.py").read_bytes()).hexdigest()
    initial = {}
    for key, j in expected.items():
        assert j["head"] == REVS["new"] and j["repeat"] is True
        assert sha256((folder / "study" / (j["module"] + ".py")).read_bytes()).hexdigest() == j["sha256"]
        if version == "new":
            assert runner == j["experiment_sha"]
        base = {k: j[k] for k in ("id", "op", "case", "module", "pr", "head", "sha256",
                                  "experiment_sha", "protocol", "calls", "profile")}
        if version == "new":
            base["repeat"] = True
        initial[key] = dict(base, status="queued", fact_id=None)

    def evaluate(report):
        jobs = {r["id"]: initial[r["id"]].copy() for r in report["results"]}
        control.consume(jobs, report, updated)
        assert all(j["status"] in ("verified", "failed") for j in jobs.values())
        return jobs

    clean = evaluate(raw)
    for key, job in clean.items():
        assert all(expected[key][k] == value for k, value in job.items() if k != "study")
        assert job["study"] == {k: v for k, v in expected[key]["study"].items()
                               if version == "new" or k != "audit"}
    prior = control.publish(history)
    assert prior == [f for f in before["facts"] if f["run_id"] in history]
    facts = control.publish(history | clean)
    if version == "new":
        assert facts == [f for f in after["facts"] if f["run_id"] in history or f["run_id"] in clean]
    strategies = [f for f in facts if f["kind"] == "strategy"]
    extra = defaultdict(list)
    for f in strategies:
        if f["run_id"] in clean:
            # A duplicate must match the original recommendation and the complete source cohort.
            original, = [p for p in prior if p["kind"] == "strategy" and p["op"] == f["op"]
                         and p["case"] == f["case"] and p["statement"] == f["statement"]]
            assert {(history[k]["case"], history[k]["sha256"]) for k in original["evidence"]} == {
                (clean[k]["case"], clean[k]["sha256"]) for k in f["evidence"]}
            extra[tuple(f["evidence"])].append(f)
    cohorts = [dict(op=group[0]["op"], cases=[f["case"] for f in group], statement=group[0]["statement"])
               for group in extra.values()]
    decisions = {k: j["study"]["selected"] for k, j in clean.items()}
    accepted = sum(j["status"] == "verified" for j in clean.values())
    adopted = sum(j["study"]["decision"] == "保留候选" for j in clean.values())
    summary = dict(accepted=accepted, adopted=adopted, baseline=accepted-adopted,
                   measurements=len(facts)-len(strategies), strategy_indexes=len(strategies),
                   strategy_groups=len({tuple(f["evidence"]) for f in strategies}),
                   audited=sum("audit" in j["study"] for j in clean.values()))

    rejected = {}
    for fault in FAULTS:
        modified = deepcopy(raw)
        for row in modified["results"]:
            study = row["study"]
            if fault == "missing_audit":
                del study["audit"]
            elif fault == "wrong_seed":
                study["audit"]["seed"] = 193
            elif fault == "wrong_runner":
                study["audit"]["runner"] = "0" * 64
            elif fault == "postcheck_false":
                study["audit"]["postcheck"] = False
            elif fault == "short_timing":
                row["candidate_samples"].pop()
            elif fault == "cpu_failed":
                row["cpu_check"] = "failed"
        rejected[fault] = sum(j["status"] == "failed" for j in evaluate(modified).values())

    # One new contradictory observation only. Other repeats do not enter this scenario.
    name = "llama-8b-b1-bf16"
    record, = [deepcopy(r) for r in raw["results"] if expected[r["id"]]["module"] == "topp_tile"
               and expected[r["id"]]["case"] == name]
    key = record["id"]
    original, = [f for f in prior if f["kind"] == "strategy" and f["op"] == "TopPMaskFwdOp" and f["case"] == name]
    indexes = {f["id"] for f in prior if f.get("evidence") == original["evidence"]}
    assert history[original["run_id"]]["sha256"] == record["sha256"]
    assert clean[key]["study"]["decision"] == "保留候选"
    record["candidate_samples"][0] = record["baseline_samples"][0]
    changed = evaluate(dict(raw, results=[record]))
    assert changed[key]["status"] == "verified" and changed[key]["study"]["decision"] == "保留基线"
    altered = control.publish(history | changed)
    retained = len(indexes.intersection(f["id"] for f in altered))
    assert device_digest(raw) == DEVICE_SHA
    return dict(summary=summary, decisions=decisions, extra=cohorts, rejected=rejected,
                retained=retained, indexes=len(indexes), case=name,
                control_sha256=sha256((folder / "study/control.py").read_bytes()).hexdigest())


def isolate(version, logs):
    archive = subprocess.check_output(["git", "-c", "protocol.allow=never", "-C", str(REPO), "archive",
                                       "--format=zip", REVS[version] + ":scripts/verification", "runner.py", "study"])
    with TemporaryDirectory() as temp, ZipFile(BytesIO(archive)) as z:
        folder = Path(temp)
        for name in z.namelist():
            if name.endswith(".py") and not Path(name).name.startswith("test_"):
                z.extract(name, folder)
        sys.path.insert(0, temp)
        return run(version, folder, logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--controller", choices=REVS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if args.controller:
        print(json.dumps(isolate(args.controller, args.logs)))
    else:
        # Fresh interpreters keep both archived versions and their imports isolated.
        command = [sys.executable, "-I", "-B", "-X", "utf8", __file__, str(args.logs), "--controller"]
        old, new = [json.loads(subprocess.check_output([*command, version])) for version in REVS]
        assert old["decisions"].keys() == new["decisions"].keys()
        assert old["indexes"] == new["indexes"] and not new["extra"]
        output = dict(
            versions=REVS, control_sha256=dict(old=old["control_sha256"], new=new["control_sha256"]),
            real=dict(total=len(old["decisions"]), device_sha256=DEVICE_SHA,
                      scope="同一批 910B2C 真实回执的离线重放，仅比较控制端 consume 和 publish。旧版按相同任务集合评估，不模拟旧版调度。累计测量数仅含研究任务，另有 3 条早期试点。",
                      old=old["summary"], new=new["summary"],
                      same_decisions=sum(v == new["decisions"][k] for k, v in old["decisions"].items()),
                      extra_strategy_indexes=old["summary"]["strategy_indexes"]-new["summary"]["strategy_indexes"],
                      extra_strategy_groups=old["summary"]["strategy_groups"]-new["summary"]["strategy_groups"],
                      extra_cohorts=old["extra"]),
            faults_note="离线故障注入。每种条件独立修改 105 份回执副本中的一个字段，不是实际硬件错误。",
            faults=[dict(id=k, label=v, total=len(old["decisions"]), old_rejected=old["rejected"][k],
                         new_rejected=new["rejected"][k]) for k, v in FAULTS.items()],
            conflict=dict(op="TopPMaskFwdOp", case=old["case"], dtype="BF16",
                          scenario="离线模拟，仅向原快照追加同源码一例，将首对候选耗时改为与基线持平，6 对下降变为 5 对。统计原策略组的索引保留量。",
                          original_indexes=old["indexes"], old_indexes_retained=old["retained"],
                          new_indexes_retained=new["retained"]))
        print(json.dumps(output, indent=2, ensure_ascii=False))

"""只读比较 910B2C 重测任务与此前最近一次可比的已验证选型。"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import control, report


OUTCOMES = ("两次保留同一候选", "两次保留基线", "选型改变", "复测失败", "无可比记录")
FIELDS = ("baseline", "candidate", "baseline_us", "candidate_us", "wins", "selected")
IDENTITY = ("op", "case", "module", "sha256", "calls")


def measurements(job):
    """用控制端原判据复算，历史任务没有执行器摘要时不补填。"""
    if not job or job["status"] != "verified":
        return [""] * len(FIELDS)
    key = job["id"]
    replay = dict(job, status="queued")
    device, _, env = job["environment"].partition(" ")
    control.consume({key: replay}, dict(device=device, environment=env, results=[dict(job, error="")]), "")
    if any(replay[k] != job[k] for k in ("status", "study", "baseline_us", "candidate_us")):
        raise ValueError(f'{job["op"]} {job["case"]} 的样本与选型或摘要不一致')
    study = job["study"]
    wins = sum(b < a for a, b in zip(job["baseline_samples"], job["candidate_samples"], strict=True))
    return [study["baseline"], study["candidate"], round(job["baseline_us"], 4),
            round(job["candidate_us"], 4), wins, study["selected"]]


def generate(snapshot, pr, output):
    jobs = [j for j in snapshot["jobs"] if j["protocol"] == control.PROTOCOL]
    current = [j for j in jobs if j["pr"] == pr and j["status"] != "superseded"]
    heads = {j["head"] for j in current}
    if pr < 1 or len(heads) != 1 or not re.fullmatch("[0-9a-f]{40}", current[0]["head"]):
        raise ValueError("指定 PR 须有且仅有一个有效复测提交")
    head = heads.pop()
    expected = {j["id"]: j for j in report.archive_plan(pr, head, current)}
    if len(current) != len(expected) or {j["id"] for j in current} != expected.keys():
        raise ValueError("复测任务重复或与计划不符")

    counts = defaultdict(Counter)
    rows = []
    for j in sorted(current, key=lambda x: (x["op"], x["case"])):
        op, case, module = j["op"], j["case"], j["module"]
        if (j["status"] not in ("verified", "failed") or j.get("repeat") is not True
                or j["environment"].partition(" ")[0] != control.DEVICE
                or any(j[k] != expected[j["id"]][k] for k in (*IDENTITY, "experiment_sha"))):
            raise ValueError(f"{op} {case} 的复测身份或状态无效")
        prior = max((old for old in jobs if old["pr"] != pr and old["status"] == "verified"
                     and old["updated"] < j["updated"] and old["environment"].startswith(control.DEVICE + " ")
                     and all(old[k] == j[k] for k in IDENTITY)), key=lambda old: old["updated"], default=None)
        if prior and (type(prior["pr"]) is not int or prior["pr"] <= 0 or not re.fullmatch("[0-9a-f]{40}", prior["head"])
                      or prior["id"] != f'pr{prior["pr"]}-{prior["head"]}-{module}-{case}-{control.PROTOCOL}'):
            raise ValueError(f"{op} {case} 的历史任务身份无效")
        passed = j["status"] == "verified"
        before, after = measurements(prior), measurements(j)
        if not passed:
            outcome = "复测失败"
        elif not prior:
            outcome = "无可比记录"
        elif prior["study"]["selected"] != j["study"]["selected"]:
            outcome = "选型改变"
        else:
            outcome = "两次保留基线" if j["study"]["decision"] == "保留基线" else "两次保留同一候选"
        kind = import_module("study." + module).CASES[case]["backend"]
        for group in (("", ""), (kind, ""), (kind, op)):
            counts[group][outcome] += 1
        rows.append([op, case, kind, module, j["sha256"], j["calls"], (prior or {}).get("pr"),
                     (prior or {}).get("head"), *before, pr, head, *after, j["experiment_sha"],
                     389 if passed else "", outcome])

    lines = ["# 910B2C 复测选型对照", "", f"PR #{pr} · 提交 {head}", "",
             "[逐例对照](comparison.csv)按算子、用例、设备型号、协议、模块、源码摘要和调用次数匹配此前最近一次验证通过的任务。"
             "两次各自计算基线和候选耗时中位数（µs）。wins 是 6 对中候选严格更快的对数。初筛中位数和 6 对耗时均下降才保留候选。", "",
             "本次验证通过的任务在计时后还通过种子 389 的数值和输入检查，执行器摘要与任务一致。"
             "早期任务可能缺少执行器摘要。两次选型一致仅说明本次比较可复现，不代表 950PR 验收通过。", "",
             "| 实现 | 算子 | 用例 | " + " | ".join(OUTCOMES) + " |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    labels = {"": "合计", "tilelang": "纯 TileLang", "hybrid": "TileLang 混合", "torch": "框架对照"}
    for (kind, op), c in sorted(counts.items()):
        lines.append(f"| {labels[kind]} | {op or '全部'} | {sum(c.values())} | " +
                     " | ".join(str(c[k]) for k in OUTCOMES) + " |")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "case", "backend", "module", "sha256", "calls", "previous_pr", "previous_head",
                         *("previous_" + k for k in FIELDS), "repeat_pr", "repeat_head", *("repeat_" + k for k in FIELDS),
                         "experiment_sha", "postcheck_seed", "outcome"])
        writer.writerows(rows)
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(json.loads(args.snapshot.read_bytes()), args.pr, args.output)

"""Offline study report. Only the two public outputs may leave the private workspace."""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import control


def error_name(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z_0-9]{0,48}(Error|Exception|Interrupt|Exit)", value) else "错误已脱敏"


def archive_plan(pr, head, batch):
    modules = list(dict.fromkeys(j["module"] for j in batch))
    hashes = control.hashes(modules)
    runners = {j.get("experiment_sha") for j in batch}
    if len(runners) != 1:
        raise ValueError("同一提交混用了多个执行器版本")
    runner = runners.pop()
    if runner is not None:
        hashes["experiment"] = runner
    target = dict(pr=pr, head=head, modules=modules, hashes=hashes)
    if any(j.get("repeat") for j in batch):
        if not runner or not all(j.get("repeat") for j in batch):
            raise ValueError("复测任务缺少执行器版本或复测标记")
        target["repeat"] = {m: [j["case"] for j in batch if j["module"] == m] for m in modules}
    return control.plan(target, "", "")


def generate(raw, snapshot, output):
    rows = raw["results"]
    ids = {r["id"] for r in rows}
    keys = {(r["id"], r["head"]) for r in rows}
    matches = [j for j in snapshot["jobs"] if (j["id"], j["head"]) in keys]
    saved = {j["id"]: j for j in matches}
    revisions = {(j["pr"], j["head"]) for j in saved.values()}
    if (raw["device"] != control.DEVICE or len(ids) != len(rows) or ids != saved.keys()
            or len(matches) != len(ids) or len(revisions) != 1):
        raise ValueError("回执须来自单个 910B2C 研究批次，且每个任务在快照中唯一匹配")
    pr, head = revisions.pop()
    if type(pr) is not int or pr <= 0 or not re.fullmatch("[0-9a-f]{40}", head):
        raise ValueError("PR 或提交号无效")
    batch = [j for j in snapshot["jobs"]
             if (j["pr"], j["head"], j["protocol"]) == (pr, head, control.PROTOCOL)]
    modules = {j["module"] for j in batch}
    plan = archive_plan(pr, head, batch)
    jobs = {j["id"]: j for j in plan}
    if ids != jobs.keys():
        raise ValueError("归档未覆盖该提交的完整复验计划")
    for r in rows:
        key = r["id"]
        if (key not in jobs or r["head"] != head or r["sha256"] != jobs[key]["sha256"]
                or any(saved[key][k] != jobs[key][k] for k in ("sha256", "protocol", "module", "op", "case", "calls", "profile"))):
            raise ValueError("任务、提交或源码摘要与本地研究模块不符")

    # Replay the same ranking, CPU gate, six-pair timing check and median calculation.
    control.consume(jobs, raw, "")
    counts = defaultdict(Counter)
    details, profiles, failures = [], [], []
    for r in rows:
        j, s = jobs[r["id"]], saved[r["id"]]
        op, case = j["op"], j["case"]
        valid = j["status"] == "verified"
        if any(s.get(k) != j.get(k) for k in (
                "status", "cpu_check", "environment", "kb_status", "fact_id", "reason",
                "baseline_samples", "candidate_samples", "baseline_us", "candidate_us", "study")):
            raise ValueError(f"{op} {case} 的状态、样本、中位数或候选决策不一致")
        mod = import_module("study." + j["module"])
        meta, variants = mod.CASES[case], mod.variants(case)
        study = r["study"] if isinstance(r.get("study"), dict) else {}
        info = j.get("study", {})
        decision = info.get("decision", "失败")
        candidate = study.get("candidate")
        rejected = study.get("rejected", {})
        excluded = "、".join(f"{v}={error_name(rejected[v])}" for v in variants
                            if isinstance(rejected, dict) and v in rejected)
        error = error_name(r["error"]) if r["error"] else "" if valid else "未通过复验或协议校验"
        if not valid:
            failures.append(f"| {op} | {case} | {error} | {excluded or '—'} |")
        counts[op][decision] += 1
        profile = info.get("profile")
        if j["profile"]:
            def part(arm):
                if not profile:
                    return "未采集"
                p = profile[arm]
                return f'{p["tasks"]} / {p["sum_us"]:.3f} / {p["longest_us"]:.3f}'
            profiles.append(f"| {op} | {case} | {part('baseline')} | {part('candidate')} |")
        a, b = j["baseline_us"], j["candidate_us"]
        details.append(dict(op=op, case=case, backend=meta["backend"], shape="×".join(map(str, meta["shape"])),
                            other_shape="×".join(map(str, meta.get("other_shape", []))),
                            dtype=meta["dtype"], chunks=meta.get("chunks", 4 if meta.get("large") or
                                                                  j["module"] == "causal_conv" else 1),
                            calls=j["calls"], status=j["status"],
                            cpu_check=j["cpu_check"], baseline=next(iter(variants)),
                            candidate=candidate if isinstance(candidate, str) and candidate in variants else "",
                            selected=info.get("selected", ""),
                            decision=decision, baseline_us=round(a, 4) if valid else "",
                            candidate_us=round(b, 4) if valid else "", speedup=round(a/b, 6) if valid else "",
                            rank_us=json.dumps(info.get("rank_us", {}), separators=(",", ":")),
                            baseline_samples=j["baseline_samples"], candidate_samples=j["candidate_samples"],
                            rejected=excluded, error=error, profile="已采集" if profile else "未采集" if j["profile"] else "",
                            sha256=j["sha256"], head=head))
        if j.get("repeat") or j.get("postcheck"):
            details[-1].update(postcheck_seed=info.get("audit", {}).get("seed", ""),
                               experiment_sha=j["experiment_sha"])

    published = [f for f in snapshot["facts"] if f["run_id"] in ids or (f["pr"], f["head"]) == (pr, head)]
    expected = {f["id"]: f for f in control.publish(jobs)}
    if len(published) != len(expected) or {f["id"]: f for f in published} != expected:
        raise ValueError("复验结果与台账已发布的测量事实或策略不一致")
    strategies = {tuple(f["evidence"]): f["statement"] for f in expected.values() if f["kind"] == "strategy"}
    totals = Counter(j["op"] for j in plan)
    valid_count = len(rows) - len(failures)
    chosen = sum(c["保留候选"] for c in counts.values())
    collected = sum(d["profile"] == "已采集" for d in details)
    tilelang = sum(d["backend"] == "tilelang" for d in details)
    hybrid = sum(d["backend"] == "hybrid" for d in details)
    mixed = f"混合实现 {hybrid} 例、" if hybrid else ""
    lines = ["# Ascend 910B2C 单卡候选复验", "", f"PR #{pr} · 提交 {head}", "",
             f"本批收到 {len(rows)} 条回执，有效 {valid_count} 例，失败 {len(failures)} 例。"
             f"保留候选 {chosen} 例，保留基线 {valid_count - chosen} 例。"
             f"已核对 {valid_count} 条测量事实。跨形状策略按证据集合去重后共 {len(strategies)} 条。", "",
             f"本批 TileLang {tilelang} 例、{mixed}框架对照 {len(rows) - tilelang - hybrid} 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。", "",
             "种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。"
             "筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。", "",
             "| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |", "|---|---:|---:|---:|---:|---:|"]
    for op, total in totals.items():
        c = counts[op]
        lines.append(f"| {op} | {sum(c.values())} / {total} | {c['保留候选'] + c['保留基线']} | "
                     f"{c['保留候选']} | {c['保留基线']} | {c['失败']} |")
    lines += ["", "[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，"
              "speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。"]
    if all(j.get("postcheck") for j in plan):
        lines.append("本批另要求第三种子 389 在计时后通过输入和输出检查。仅前两种宽度参与策略提炼，"
                     "16384 列留出任务须从上次已发布的同精度策略获得准入，独立测量且不扩大该策略范围。")
    if plan[0].get("repeat"):
        lines.append("复测还要求计时后用种子 389 重新校验两版的输出和输入完整性，并核对执行器摘要。"
                     "复测仅发布实测记录，不能独立形成跨形状策略。")
    if any(d["chunks"] > 1 and d["op"] == "RMSNormFwdOp" for d in details):
        lines.append("超大 RMSNorm 分 4 块并计入拷贝。")
    if "moe_shared" in modules:
        lines.append("共享专家中间维度 18432 的两例按四块做上投影，计入转换和拼接。")
    if "causal_conv" in modules:
        lines.append("因果卷积按四个批次处理打包序列。Conv2d 按原用例名和独立后缀派生两轮种子。")
    if "moe_grouped" in modules:
        lines.append("分组矩阵乘在专家数不小于 32 时分四块，路由与布局转换均计时。")
    if set(modules) & {"gla_verified", "delta_verified"}:
        lines.append("两版均为 PyTorch 框架实现。先用 CPU 递推核对同卡 FLA 的输出和末态，再固定输入与两项参考值。"
                     "计时只含候选或基线执行，不含 FLA、读档和校验。")
    lines += ["", "## 已发布策略", ""]
    lines += [f"- {text}（{len(evidence)} 例）" for evidence, text in strategies.items()] or ["本批无。"]
    lines += ["", "## 代表用例采集", "", f"采集成功 {collected}/{len(profiles)} 例。各列依次为任务数、总时长和最长任务时长（µs）。"
              "独立采集，不参与候选选择。总时长不代表设备忙碌并集。", "",
              "| 算子 | 用例 | 基线 | 候选 |", "|---|---|---:|---:|", *profiles]
    if failures:
        lines += ["", "## 失败明细", "", "| 算子 | 用例 | 错误 | 筛选时排除 |", "|---|---|---|---|", *failures]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=details[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--raw", "--snapshot", "--output"):
        parser.add_argument(arg, type=Path, required=True)
    args = parser.parse_args()
    generate(json.loads(args.raw.read_text(encoding="utf-8")), json.loads(args.snapshot.read_text(encoding="utf-8")), args.output)

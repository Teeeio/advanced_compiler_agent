"""Render stage reports from one validated submission per operator. No device or model calls."""
import re
from collections import defaultdict
from statistics import mean

REPO = "https://github.com/Teeeio/advanced_compiler_agent"
STAGES = {"migration": "S1 迁移", "correctness": "S2 正确性验证", "optimization": "S3 性能优化",
          "candidate": "S4 验收候选", "accepted": "S5 已验收"}
STATUS = {"active": "推进中", "blocked": "阻塞", "review": "待审核"}
MODELS = {"qwen3-235b": "Qwen3-235B", "qwen3-30b": "Qwen3-30B", "ds-v3": "DeepSeek-V3",
          "kimi-k2": "Kimi K2", "gpt-oss-120b": "GPT-OSS-120B", "gpt-oss-20b": "GPT-OSS-20B"}


def cell(text):
    return str(text).replace("|", r"\|").replace("\n", " ")


def percent(value):
    return "—" if value is None else f"{value:.3f}%"


def stage(row):
    return f"{STAGES[row['stage']]} · {STATUS.get(row['status'], row['status'])}"


def diagnosis(row, results):
    metric, target, total = row["metric"], row["target"], row["total"]
    measured = sorted((r[metric.lower() + "_pct"], cid) for cid, r in results.items()
                      if r["status"] == "measured")
    if not measured:
        return f"尚无性能实测，无法计算 {total} 例的平均 {metric}。"
    count = sum(value >= target for value, _ in measured)
    low = "、".join(f"`{cid}`（{percent(value)}）" for value, cid in measured[:2])
    label = "最低的两例依次为" if len(measured) > 1 else "本次仅测了"
    facts = f"已测 {len(measured)} 例中，{count} 例的 {metric} 达到 {target:g}%。{label} {low}。"
    if len(measured) != total or row["score"] is None:
        return facts + "当前证据不足以计算全量成绩。"
    gap = row["score"] - target
    result = f"**平均 {metric} {percent(row['score'])}**，"
    if gap < 0:
        return result + f"距 {target:g}% 目标还差 {-gap:.3f} 个百分点。\n\n" + facts
    return result + (f"相对 {target:g}% 目标的余量为 {gap:.3f} 个百分点。"
                     "建议同条件复测，确认波动是否会影响结论。\n\n") + facts


def operator_report(row, cases, results, experience):
    op, commit = row["operator"], row["commit"]
    source = f"{REPO}/tree/{commit}/operators/{op}/submission"
    metric, score, target = row["metric"], row["score"], row["target"]
    values = {cid: r[metric.lower() + "_pct"] for cid, r in results.items() if r["status"] == "measured"}
    out = [f"# {op}", "", f"[项目进度](../README.md) · [提交材料 {commit[:8]}]({source}) · {row['updated']}", "",
           f"**{stage(row)}** · {row['owner']} · {row['route']}", "", row["summary"], "",
           "## 当前版本", "",
           f"正确性通过 {row['passed']}/{len(cases)}。{diagnosis(row, results)}"]
    if score is not None and row.get("baseline") is not None:
        out += ["", f"相对基线 {percent(row['baseline'])} 变化 {score-row['baseline']:+.3f} 个百分点。"]
    if row["best"] is not None and row.get("best_commit"):
        out += ["", f"[本路线历史最佳 {percent(row['best'])}]({REPO}/commit/{row['best_commit']})"]
    if row["stage"] != "accepted":
        out += ["", "> 这里展示开发阶段证据，正式验收尚未确认。"]
    if row["blocker"]:
        out += ["", f"**当前阻塞**　{row['blocker']}"]
    out += ["", f"**下一步**　{row['next']}", "", "## 逐例实测", "",
            f"用例内取平均耗时，完整版本按官方用例等权平均 {metric}。分组仅供定位问题。差值为实测减目标，单位为百分点。"]
    groups = defaultdict(list)
    for cid in cases:
        model = next((name for prefix, name in MODELS.items() if cid.startswith(prefix + "-")), "通用场景")
        groups[model].append(cid)
    for model, ids in groups.items():
        covered = [values[c] for c in ids if c in values]
        avg = percent(mean(covered)) if len(covered) == len(ids) else "待补齐"
        out += ["", f"### {model} · {len(covered)}/{len(ids)} 已测 · {metric} {avg}", "",
                f"| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | {metric} | 差值 |",
                "|---|---|---:|---|---:|---:|---:|"]
        for cid in ids:
            params = cases[cid]["params"]
            if "hidden_states" in params and "w_gate_up" in params:
                shape, dtype = params["hidden_states"]
                experts, gate, _ = params["w_gate_up"][0]
                k = params["top_k"] if "top_k" in params else params["topk_ids"][0][-1]
                detail = f"{shape[0]}×{shape[1]} {dtype} · E={experts}, K={k}, F={gate//2}"
            elif "x" in params and "dim" in params:
                shape, dtype = params["x"]
                detail = f"{'×'.join(map(str, shape))} {dtype} · dim={params['dim']}"
            else:
                detail = cell(params)
            result = results.get(cid, {})
            error = result.get("correctness", {}).get("max_abs_err")
            err = "—" if error is None else f"{error:.4g}"
            if cid in values:
                val = values[cid]
                stats = f"{cell(result['backend'])} | {result['latency_ms']*1000:.3f} | {percent(val)} | {val-target:+.3f}"
            else:
                stats = f"{cell(result.get('reason') or result.get('status', '未提交'))} | — | — | —"
            out.append(f"| `{cid}` | {detail} | {err} | {stats} |")
    out += ["", "## 提交者的分析与经验", "",
            re.sub(r"^#{1,2} ", "### ", experience.strip(), flags=re.M) or "本阶段尚未形成经验。", ""]
    return "\n".join(out)


def overview(rows):
    rows = sorted(rows, key=lambda r: (r["owner"], r["operator"]))
    out = ["# 算子进度", "", f"已登记 {len(rows)} 项，其中 {sum(r['status']=='blocked' for r in rows)} 项阻塞，"
           f"{sum(r['stage']=='accepted' for r in rows)} 项已验收。未登记的算子不计入此表。", "",
           "点击算子查看模型分组、逐例结果和经验。平均值只取同一版本的完整用例。开发成绩达到目标后仍需确认验收。", "",
           "| 负责人 | 算子 | 路线 | 阶段与状态 | 已测 | 当前均值 | 目标 | 最佳 | 更新 |",
           "|---|---|---|---|---:|---:|---:|---:|---|"]
    for row in rows:
        op = row["operator"]
        out.append(f"| {cell(row['owner'])} | [{op}](operators/{op}.md) | {cell(row['route'])} | {stage(row)} | "
                   f"{row['tested']}/{row['total']} | {row['metric']} {percent(row['score'])} | "
                   f"{row['target']:g}% | {percent(row['best'])} | {row['updated']} |")
    out += ["", "## 阻塞与下一步", ""]
    for row in rows:
        blocked = f"受阻于{row['blocker']}。 " if row["blocker"] else ""
        out.append(f"- **{row['operator']}**　{blocked}{row['next']}")
    return "\n".join(out) + "\n"

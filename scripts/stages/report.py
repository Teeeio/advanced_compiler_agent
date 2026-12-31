"""Render stage reports from one validated submission per operator. No device or model calls."""
import re
from collections import defaultdict
from html import escape
from statistics import mean

from check import RULES, active_case_set, development_cases
from development_profiles import PROFILES

REPO = "https://github.com/Teeeio/advanced_compiler_agent"
STAGES = {"migration": "S1 迁移", "correctness": "S2 正确性验证", "optimization": "S3 性能优化",
          "candidate": "S4 验收候选", "accepted": "S5 已验收"}
STATUS = {"active": "推进中", "blocked": "阻塞", "review": "待技术复核"}
MODELS = {"qwen3-235b": "Qwen3-235B", "qwen3-30b": "Qwen3-30B", "ds-v3": "DeepSeek-V3",
          "kimi-k2": "Kimi K2", "glm45": "GLM-4.5", "ds-v32": "DeepSeek-V3.2", "llama-8b": "Llama 8B", "gpt-oss-120b": "GPT-OSS-120B", "gpt-oss-20b": "GPT-OSS-20B",
          "llama3-8b": "Llama 3 8B", "gptj-6b": "GPT-J 6B", "phi-2": "Phi-2"}


def cell(text):
    return str(text).replace("|", r"\|").replace("\n", " ")


def percent(value):
    return "—" if value is None else f"{value:.3f}%"


def excerpt(text, limit):
    """Keep the submitter's wording and prefer a clause boundary over a cut word."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    stop = max(text.rfind(c, 0, limit) for c in "，、。； ")
    return text[:stop if stop > limit // 2 else limit].rstrip() + "…"


def note_parts(row):
    # Extract facts already supplied in submission.json. Never infer causes from a score.
    sentences = [s.strip() for s in re.split("[。；\n]", row["summary"]) if s.strip()]
    action = next((s for s in sentences if re.search(
        "改动|合并|复用|替换|改用|切换|改为|迁移|分块|调整|修复|保留|分桶|减少|实现|新增|融合|消除|优化了", s)),
        row["summary"])
    action = re.sub(r"^.*?改动[：:]", "", action)
    parts = [("本轮", excerpt(action, 58))]
    if row["blocker"]:
        issues = [s.strip() for s in re.split("[。；\n]", row["blocker"]) if s.strip()]
        issue = next((s for s in issues if re.search("限制|受限|瓶颈|不足|待核对|未确认|无法|不支持|仍需", s)),
                     next((s for s in issues if "个百分点" not in s), row["blocker"]))
        parts.append(("瓶颈", excerpt(issue, 54)))
    plan = re.sub(r"^下一步[：: ]*", "", row["next"].strip()).split("。")[0]
    parts.append(("下一步", excerpt(plan or row["next"], 54)))
    return parts


def auto_note(row):
    return " · ".join(f"{label}　{text}" for label, text in note_parts(row)[:2])


def stage(row):
    state = STATUS[row["status"]]
    if row["status"] == "review":
        if row["stage"] == "candidate":
            state = "待正式验收"
        elif row["stage"] == "migration" and not row["tested"] and not row["passed"]:
            state = "待复验"
    return f"{STAGES[row['stage']]} · {state}"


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


def legacy_reference(experience):
    # Migration notes quote old runs. They never enter the score or best result.
    legacy = re.search(r"旧版 (\d+) 条记录的 (MBU|MFU) 均值为 (\d+\.\d+)%。"
                       r"(?:独立保留第(\d+)轮原始计时，按其记录字节量与耗时复算历史均值为 (\d+\.\d+)%。)?",
                       experience)
    if not legacy:
        return ""
    n, metric, old, run, value = legacy.groups()
    source = f"第 {run} 轮" if run else f"旧版 {n} 条记录"
    return f"{source}平均 {metric} {value or old}%"


def summary(row, results, experience):
    total = row["total"]
    out = [f"**{stage(row)}** · 负责人 {row['owner']} · {row['route']}"]
    if case_set := row.get("case_set"):
        out[0] += f" · 用例版本 `{case_set}`"
    if not results:
        out += [f"**本轮未实测**　共 {total} 例待验证，尚无正确性或性能结论。"]
        if legacy := legacy_reference(experience):
            out += [f"**历史参考**　{legacy}，不计入本轮成绩。"]
    else:
        failed = sum(r["status"] == "failed" for r in results.values())
        counts = [f"共 {total} 例"]
        if row["passed"]:
            counts.append(f"正确性通过 {row['passed']} 例")
        if failed:
            counts.append(f"运行失败 {failed} 例")
        remaining = total - row["passed"] - failed
        if remaining:
            counts.append(f"待验证 {remaining} 例")
        out += ["**本轮验证**　" + "，".join(counts) + "。", diagnosis(row, results)]
    if row["blocker"]:
        out += [f"**当前阻塞**　{row['blocker']}"]
    out += [f"**下一步**　{row['next']}"]
    return "\n\n".join(out)


def operator_report(row, cases, results, experience):
    op, commit = row["operator"], row.get("commit")
    header = "本地预览 · 未发布 · 不含历史最佳成绩"
    if commit:
        source = f"{REPO}/tree/{commit}/operators/{op}/submission"
        header = f"[项目进度](../README.md) · [提交材料 {commit[:8]}]({source}) · {row['updated']}"
    metric, score, target = row["metric"], row["score"], row["target"]
    values = {cid: r[metric.lower() + "_pct"] for cid, r in results.items() if r["status"] == "measured"}
    image = f"../versions/{op}/{commit}.svg" if commit else "overview.svg"
    out = [f"# {op}", "", header, "",
           f"[![{op} · {metric} 与用例覆盖]({image})]({image})", "",
           f"**自动摘录**　{escape(cell(auto_note(row)))}", ""]
    correction = row.get("mfu_correction")
    if correction:
        raw_source = f"{REPO}/blob/{correction['commit']}/operators/{op}/submission"
        out += [f"**MFU 口径更正**　沿用原始逐例耗时、FLOPs 和正确性记录。以该型号的 FP8 Cube 标称峰值 "
                f"{correction['peak']/1e12:.10g} TFLOP/s 重新归一化，原分母为 {correction['old_peak']/1e12:.10g} TFLOP/s，"
                f"原平均 MFU 为 {percent(correction['original_score'])}。本次离线重算，未重新测量。 "
                f"[原始样本]({raw_source}/results.jsonl) · [实测环境]({raw_source}/environment.json) · "
                "[华为 950PR 技术规格](https://www.hiascend.com/zh/hardware/processor)", ""]
    elif commit:
        out += ["**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。", ""]
    out += [summary(row, results, experience), "", f"**提交说明**　{row['summary']}"]
    if score is not None and row.get("baseline") is not None:
        out += ["", f"相对基线 {percent(row['baseline'])} 变化 {score-row['baseline']:+.3f} 个百分点。"]
    if row.get("best") is not None and row.get("best_commit"):
        best_label = "同路线同用例历史最佳" if row.get("case_set") else "本路线历史最佳"
        out += ["", f"[{best_label} {percent(row['best'])}]({REPO}/commit/{row['best_commit']})"]
    legacy = row.get("case_set")
    mode = row.get("case_reduce") or (PROFILES[op]["protocol"]["case_reduce"] if legacy else "mean")
    reduction = {"mean": "取样本耗时的平均值", "median": "取样本耗时的中位数",
                 "mean_of_order_scores": "按正反序各 15 次的均时分别换算指标，再对两序指标等权平均（耗时列为 30 次均时）",
                 "median_of_round_medians": "先取每轮样本的中位数，再取各轮中位数"}[mode]
    out += ["", "## 逐例记录", "",
            f"开发记录每例{reduction}，完整版本按同一用例版本等权平均 {metric}。分组仅供定位问题。差值为实测减目标，单位为百分点。"
            "验收与复测另取预热后至少三次的中位数。"]
    out.extend(case_table(cases, results, metric, target, values, "旧交付用例" if legacy else "团队清单用例"))
    out += ["", "## 提交者的分析与经验", ""]
    if correction:
        out += [f"[查看原提交的分析与历史口径]({raw_source}/experience.md)", ""]
    else:
        out += [re.sub(r"^#{1,2} ", "### ", experience.strip(), flags=re.M) or "本阶段尚未形成经验。", ""]
    return "\n".join(out)


def pending_report(op):
    case_set = active_case_set(op)
    rule, cases = RULES[op], development_cases(op, case_set)
    metric, target = rule["metric"], rule["target"]
    out = [f"# {op}", "", f"[项目进度](../README.md) · [原交付]({REPO}/tree/team/operators/{op}) · "
           f"[首次提交]({REPO}/blob/team/docs/guides/stages.md)", "",
           f"**尚无分阶段提交** · 原登记人 {rule['owner']} · {len(cases)} 例 · 平均 {metric} ≥ {target}%", "",
           "下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。", "",
           f"`python -B scripts/stages/check.py {op} --describe`", ""]
    if case_set:
        out += [f"**当前用例版本**　`{case_set}`", ""]
    out.extend(case_table(cases, {}, metric, target, {}, "旧交付用例" if case_set else "团队清单用例"))
    return "\n".join(out) + "\n"


def shape_text(params):
    pieces = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], list) and isinstance(value[1], str):
            shape = "×".join(map(str, value[0])) or "标量"
            pieces.append(f"{key} {shape} {value[1]}")
        elif isinstance(value, list) and len(value) > 8:
            pieces.append(f"{key}（{len(value)} 项）")
        else:
            pieces.append(f"{key}={value}")
    return cell(" · ".join(pieces))


def case_table(cases, results, metric, target, values, case_label="团队清单用例"):
    out = []
    groups = defaultdict(list)
    for cid in cases:
        model = next((name for prefix, name in MODELS.items() if cid.startswith(prefix + "-")), "通用场景")
        groups[model].append(cid)
    for model, ids in groups.items():
        covered = [values[c] for c in ids if c in values]
        avg = percent(mean(covered)) if len(covered) == len(ids) else "待补齐"
        coverage = (f"性能已测 {len(covered)}/{len(ids)} · {metric} {avg}" if covered
                    else f"共 {len(ids)} 例 · 暂无性能实测")
        out += ["", f"### {model} · {coverage}", "",
                f"| {case_label} | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | {metric} | 差值 |",
                "|---|---|---:|---|---:|---:|---:|"]
        for cid in ids:
            detail = shape_text(cases[cid]["params"])
            result = results.get(cid, {})
            error = result.get("correctness", {}).get("max_abs_err")
            err = "—" if error is None else f"{error:.4g}"
            if cid in values:
                val = values[cid]
                stats = f"{cell(result['backend'])} | {result['latency_ms']*1000:.3f} | {percent(val)} | {val-target:+.3f}"
            else:
                label = {"verified": "正确性通过", "failed": "失败", "skipped": "跳过", "unmeasured": "未测"}
                state = label.get(result.get("status"), "未提交")
                reason = f" · {cell(result['reason'])}" if result.get("reason") else ""
                stats = f"{state}{reason} | — | — | —"
            out.append(f"| `{cid}` | {detail} | {err} | {stats} |")
    return out


def overview(rows):
    rows = sorted(rows, key=lambda r: (r["owner"], r["operator"]))
    pending = sorted(RULES.keys() - {r["operator"] for r in rows})
    out = ["# 75 算子进度", "", f"已提交 **{len(rows)}/{len(RULES)}** · 待提交 {len(pending)} · "
           f"阻塞 {sum(r['status']=='blocked' for r in rows)} · "
           f"验收候选 {sum(r['stage']=='candidate' for r in rows)} · 已验收 {sum(r['stage']=='accepted' for r in rows)}", "",
           f"[项目入门]({REPO}/blob/team/docs/guides/quickstart.md) · [提交指南]({REPO}/blob/team/CONTRIBUTING.md) · "
           f"[Agent 约定]({REPO}/blob/team/AGENTS.md) · [问题与共用优化建议](problems.md)", "",
           "点算子查看模型分组、逐例结果和经验。按同版全部用例等权平均。开发实测达到目标后仍需确认验收。"
           f"[统一验收与复测]({REPO}/blob/team/docs/acceptance/README.md)按访存型 MBU、计算受限型 MFU 复核。", "",
           "| 负责人 | 算子 | 路线 | 阶段与状态 | 性能实测 | 当前均值 | 目标 | 差值（百分点） | 最佳 | 更新 |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        op = row["operator"]
        gap = "—" if row["score"] is None else f"{row['score']-row['target']:+.3f}"
        coverage = f"{row['tested']}/{row['total']}" if row["tested"] else f"待测（共 {row['total']} 例）"
        case_set = row.get("case_set")
        active = active_case_set(op)
        if case_set:
            coverage += f" · `{case_set}`"
        elif active:
            coverage += f" · 旧版记录，当前提交用 `{active}`"
        out.append(f"| {cell(row['owner'])} | [{op}](operators/{op}.md) | {row['route']} | {stage(row)} | "
                   f"{coverage} | {row['metric']} {percent(row['score'])} | "
                   f"{row['target']:g}% | {gap} | {percent(row['best'])} | {row['updated']} |")
    out += ["", "## 阻塞与下一步", ""]
    for row in rows:
        blocked = f"受阻于{row['blocker']} " if row["blocker"] else ""
        out.append(f"- **{row['operator']}**　{blocked}{row['next']}")
    if pending:
        out += ["", "## 尚未按新流程提交", "", "原登记人来自历史交付清单。新负责人以实际提交为准。", "",
                "| 原登记人 | 算子与用例清单 | 主指标 | 目标 | 用例数 |", "|---|---|---|---:|---:|"]
        for op in sorted(pending, key=lambda k: (RULES[k]["owner"], k)):
            r = RULES[op]
            cases = development_cases(op, active_case_set(op))
            out.append(f"| {r['owner']} | [{op}](operators/{op}.md) | {r['metric']} | {r['target']}% | {len(cases)} |")
    return "\n".join(out) + "\n"

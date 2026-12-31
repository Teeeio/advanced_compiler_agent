"""Actionable review failures for PR comments and the Actions summary."""
import re

from check import BACKFILL, ENTRIES, RULES, active_case_set, development_cases, seed_for
from report import REPO
from problems import ProblemError, ProblemTemplateError

DIVIDER = "\n\n---\n\n"

FIELDS = set("""
    operator route stage status summary next owner blocker candidate_sha256 results_sha256
    device protocol case_set case_reduce source_sha256 artifact_sha256 selected repeats rounds warmup metric flush_bytes
    mbu_peak mfu_peak tilelang python torch torch_npu cann DRIVER CANN RUNTIME COMPILER TOOLKIT OPP
    op case_id params seed reason correctness max_abs_err checked_outputs total_outputs unchecked_reason
    samples_ms records latency_ms backend declared_bytes flops mbu_pct mfu_pct active_experts
""".split())


CASE_FIXES = {
    "用例重复": "每个 case_id 只保留一条本轮记录，不要拼接不同轮次的采样。",
    "输入、类型或参数不符": "核对 params 中的形状、dtype 和全部参数。实际输入不符时按清单重测。",
    "需写明原因并清空计时": "在 `reason` 写明失败、跳过或未测的原因，并将 `samples_ms` 设为 `[]`。",
    "缺少有效测试状态": "按实测情况填写 verified、measured、failed、skipped 或 unmeasured。",
    "输入种子不符": "按本用例的官方种子重新生成输入并测试，不要只改 seed。",
    "Verify 未覆盖全部输出或缺少正确性记录": "对全部输出运行 Verify，补齐 correctness 的检查数量、总数、未检查原因和最大绝对误差。",
    "计时记录不匹配": "从同一次运行导出 samples_ms 与 records，逐项核对 latency_ms 和采样次数 repeats。",
    "正反序样本顺序不符": "核对同一实现的原始采样。records 前 15 条的 order 应为 forward，后 15 条应为 reverse。",
    "正反序指标无法复算": "按正反序各 15 次的平均耗时分别计算 MFU 和 MBU，再对两序指标等权平均。",
    "耗时或执行路径错误": "用全部 samples_ms 的算术平均值填写 latency_ms，记录真实执行路径 backend。",
    "操作量或字节口径变化": "按官方参数核实 flops 与 declared_bytes。动态流量须记录实际活跃专家数。",
    "MBU 无法复算": "先核对访存字节数和平均耗时，再按 `mbu_pct = declared_bytes * 100000 / (latency_ms * mbu_peak)` 复算。",
    "MFU 无法复算": "先核对操作量和平均耗时，再按 `mfu_pct = flops * 100000 / (latency_ms * mfu_peak)` 复算。",
}

FIXES = {
    "正反序开发计分仅适用 AmaxFwdOp 的 amax-a5-1217 S3": ("environment.json", "仅该版 Amax 的 S3 允许正反序计分。其他提交按 --describe 的默认协议取证。"),
    "正反序开发计分须完整实测五例": ("results.jsonl", "同一实现的五个用例都需要正反序各 15 个原始设备耗时。缺测时补齐两序数据。"),
    "缺少 submission.json": ("submission.json", "补交本轮元信息，包含算子、负责人、路线、阶段、状态、摘要、下一步和候选指纹。"),
    "仅接收 S1 到 S4，正式验收由维护者确认": ("submission.json", "按证据将 stage 设为 migration、correctness、optimization 或 candidate。"),
    "算子或技术路线错误": ("submission.json", "operator 须与目录名一致，route 按实际实现填写 OpenTileIR 或 AscendNPU-IR。"),
    "状态无效": ("submission.json", "将 status 设为 active、review 或 blocked。"),
    "blocked 必须与阻塞原因一致": ("submission.json", "状态为 blocked 时写明 blocker，其余状态将 blocker 留为空字符串。"),
    "提交目录中有未登记文件，公共改动请单独提 PR": ("submission/", "移出缓存、日志和额外文件。源码及配套文件放入 candidate/，公共改动单独提交。"),
    "提交只允许普通文本文件": ("submission/", "移出符号链接、子模块和二进制文件，普通文本文件使用 100644 模式。"),
    "请只提交文本源码和复现材料": ("candidate/", "移出二进制文件和编译产物，保留 UTF-8 文本源码及复现说明。"),
    "请在 candidate/ 放入实际实现": ("candidate/", "补交实际生效的算子源码。说明文档和空文件不能作为实现。"),
    "缺少复现说明 candidate/README.md": ("candidate/README.md", "写明依赖版本、加载方法、运行命令、用例范围、计时口径与局限。"),
    "environment.json 的 case_set 与提交不符": ("environment.json", "核对本轮实际测试用例版本，按原始记录填写与提交一致的 case_set。"),
    "须记录 950PR 与软件版本，版本字段不可包含路径": ("environment.json", "从运行环境记录设备和工具链版本，版本字段仅填版本号，不填安装路径。"),
    "缺少实测环境 environment.json": ("environment.json", "从本次运行导出设备、工具链、计时协议、用例清单和实测源码指纹。"),
    "缺少逐例记录 results.jsonl": ("results.jsonl", "每行记录一个团队清单用例的参数、状态及实测证据。"),
    "缺少环境及源码指纹": ("environment.json", "从原始运行记录补齐 device、protocol 和 64 位十六进制 source_sha256。"),
    "environment.json 缺少或不匹配实测 artifact_sha256": ("environment.json", "核对实际加载的实现并从原始测量取回 artifact_sha256。无法确认版本时重测，不要用当前指纹替换旧值。"),
    "环境中的用例范围与结果不符": ("environment.json", "逐项比对 selected 和 results.jsonl 中的 [op, case_id]，从同次运行重新导出。"),
    "计时协议或硬件峰值不符": ("environment.json", "按开发协议核对设备计时、1 GiB 刷新及峰值。新测预热 3 次、采样 15 次，协议不符时重测。"),
    "与本批 950PR 开发环境不符": ("environment.json", "按阶段规则核对设备、驱动记录、Python、TileLang、torch、torch-npu 和 CANN 各组件。对齐后重测。"),
    "实现或路线已变化，请随附新测量，不能沿用旧成绩": ("results.jsonl", "按新实现和路线重新导出本轮结果与环境。"),
    "S2 至少需要一条正确性结果或失败记录": ("results.jsonl", "至少提交一个实际运行的正确性结果或失败记录。"),
    "S3 需要至少一例性能实测": ("results.jsonl", "提交至少一条通过正确性验证且包含性能采样的 measured 记录。"),
}


def rejection(op: str | None, detail: str, sha: str) -> str:
    # Only quote known validator messages and catalog IDs in the bot's public reply.
    retry = "**本地复查**　修正后推送到当前 PR 的来源分支。"
    fetch = f"git fetch {REPO}.git team"
    if op not in RULES:
        fixes = {
            "文件清单不完整": "核对本次 PR 的文件清单后重新检查。",
            "没有发现提交文件": "将本次算子材料提交到 `operators/<算子名>/submission/`。",
            "重命名需单独评审": "将重命名改动拆到单独的 PR。",
            "提交文件必须位于单算子的 submission/ 目录内":
                "只保留一个算子的 `operators/<算子名>/submission/`，将公共文件及其他算子拆分提交。",
            "仅允许单算子的 submission/ 目录，不可混入脚本、历史或其他算子":
                "只保留本次算子的 `operators/<算子名>/submission/` 改动。",
        }
        reason = detail if detail in fixes else "无法确认单算子提交范围"
        fix = fixes.get(reason, "核对本次 PR 的文件清单和算子目录。")
        return DIVIDER.join((
            f"**审核未通过 · 未合并**\n\n**原因**　{reason}。",
            f"**修改建议**　{fix}",
            f"{retry}\n\n```bash\n{fetch}\ngit diff --name-status FETCH_HEAD...HEAD\n```",
        ))

    cmd = f"python -B scripts/stages/check.py {op}"
    submit = f"python -B scripts/stages/submit.py {op}"
    case_set = active_case_set(op)
    cases = development_cases(op, case_set)
    if isinstance(detail, ProblemError):
        category = "模板未填完整" if isinstance(detail, ProblemTemplateError) else "PR 正文有误"
        return DIVIDER.join((
            f"**{op} · 审核未通过 · 未合并**\n\n**{category}**　{detail}。\n\n**位置**　PR 正文的 `## 问题反馈`",
            "**修改建议**　对照[提交指南](" + REPO + "/blob/team/CONTRIBUTING.md)，每行按以下顺序填写。\n\n"
            "`- 主题 | 已复现或待验证 | case_id或算子级 | 现象及证据 | 已试及结果 | 所需支持或下一步`\n\n"
            "原因未明时可选「其他」和「待验证」，写明实际现象。直接编辑并保存当前 PR 正文会重新审核，无需另开 PR。",
            f"**本地复查**　将 123 换成当前 PR 编号。运行后在 `reports/local/{op}/pr.md` 补齐正文，"
            f"复查通过后可加 `--publish` 更新原 PR。\n\n```bash\n{submit} --pr 123\n```",
        ))
    case, _, message = detail.partition(" ")
    cid = case if case in cases else None
    reason = message if cid else detail
    category = "原因"
    if (reason == "case_set 须为已登记的开发用例版本" or
            reason.startswith(f"{op} 的开发用例版本 ") and reason.endswith(" 未登记") or
            reason.startswith(f"{op} 须在 submission.json 中声明 case_set=")):
        where = "submission.json"
        reason = "本次提交的开发用例版本与仓库规则不符"
        if case_set is None:
            fix = f"按 `{cmd} --describe` 的用例取证，删除额外的 case_set 字段。"
        else:
            fix = (f"用 `{cmd} --describe` 核对当前开发用例 `{case_set}` 和计时协议。"
                   "确认实测与该版本一致后，设置 submission.json 和 environment.json 的 case_set。"
                   "测试用例或计时不符时按当前版本测量。")
    elif reason == "开发用例版本的计时协议或硬件峰值不符":
        where = "environment.json"
        fix = f"用 `{cmd} --describe` 核对设备计时、预热、采样、缓存、统计方式和峰值。同一轮实测不符合协议时重测。"
    elif reason in ("原 24 项达标成果补交需要 S4", "团队已有达标版本，替换时必须提交 S4"):
        where = "submission.json"
        rule = RULES[op]
        fix = (f"补齐 `environment.json` 和 `results.jsonl`，同一实现的 {len(cases)} 例全部验证正确，"
               f"平均 {rule['metric']} ≥ {rule['target']}%。更新 `candidate/README.md` 与 `experience.md` 后，"
               "将 `stage` 设为 `candidate`，执行 `--seal`。")
        if reason.startswith("团队"):
            fix += "同用例版本的均值不得低于 team 当前达标版本，换路线也要重新测量。"
    elif re.fullmatch(r"平均 M[BF]U 回退，基线 [0-9]+\.[0-9]{6}%，本次 [0-9]+\.[0-9]{6}%", reason):
        where = "results.jsonl"
        fix = "保留 team 已达标实现。对照逐例耗时排查回退，均值恢复到基线或更高后再提交。"
    elif reason in FIXES:
        where, fix = FIXES[reason]
    elif reason == "同一算子的提交基线已更新，请先同步 team":
        where = "submission/"
        fix = ("将团队仓最新的 `team` 合入当前分支，逐项核对该算子的实现、环境和成绩。"
               "保留已合入的进展，若实现变化需重新测量。")
        submit = f"{fetch}\ngit diff --name-status HEAD..FETCH_HEAD -- operators/{op}/submission/\n{submit}"
    elif reason == "实现与候选指纹不符，请在测试前执行 --seal":
        where = "candidate/"
        fix = f"核对候选源码和换行格式，测试前执行 `{cmd} --seal`。实现变化后须重新测试。"
    elif reason == "结果文件指纹不符":
        where = "results.jsonl"
        fix = f"核对逐例记录的内容和换行。确认与本次实测实现及环境一致后，执行 `{cmd} --seal` 更新指纹。"
    elif cid and reason in CASE_FIXES:
        where, fix = "results.jsonl", CASE_FIXES[reason]
        if reason == "输入种子不符":
            fix += f"该用例的种子为 `{seed_for(op, cid, case_set)}`。"
        elif case_set is not None and reason == "耗时或执行路径错误":
            fix = f"按 `{cmd} --describe` 的统计方式计算 latency_ms，按采样顺序保留 samples_ms，记录真实执行路径 backend。"
        elif reason == "需写明原因并清空计时":
            reason = "该用例没有有效成绩，但缺少原因或仍保留计时数据"
    elif cid and re.fullmatch(r"请提供真实的 active_experts，范围 [0-9]+ 到 [0-9]+", reason):
        where, fix = "results.jsonl", "从本次路由输入记录实际活跃专家数 active_experts，按清单复算动态字节量。"
    elif re.fullmatch(r"请填写 (summary|next|owner|blocker)", reason):
        where, fix = "submission.json", "使用不超过 500 字的字符串。仅无阻塞时的 blocker 可以留空。"
    elif op in ENTRIES and reason == "缺少 candidate/" + ENTRIES[op]:
        where, fix = "candidate/" + ENTRIES[op], "将本轮实际入口源码放到指定路径，再核对候选指纹。"
    elif re.fullmatch(r"(experience\.md|candidate/README\.md) 仍有模板占位符，请填完或移除未用草稿", reason):
        where, fix = reason.split()[0], "填写所有占位内容，删除未使用的草稿段落。"
    elif reason.startswith("S4 缺少 experience.md"):
        reason = "S4 缺少 experience.md"
        where, fix = "experience.md", (f"用 `{cmd} --templates` 在 `reports/local/{op}/` 生成草稿。"
                                      "写明优化原理、实测结果、局限与回退、下一步，引用实测 case_id 后将经验文件放入提交目录。")
    elif reason == "经验需引用实际 Case ID" or re.fullmatch(
            r"经验中缺少有效章节 (优化原理|实测结果|局限与回退|下一步)", reason):
        where, fix = "experience.md", ("用二级标题分别写明优化原理、实测结果、局限与回退、下一步，"
                                      "至少引用一个本轮真实 case_id。")
    elif re.fullmatch(r"results\.jsonl 第 [0-9]+ 行的 op 或 case_id 不在清单内", reason):
        where, fix = "results.jsonl", f"用 `{cmd} --describe` 核对算子名与用例 ID，按本次真实输入重新导出。"
    elif re.fullmatch(r"S4 要求完整且正确的全量测试，已测 [0-9]+/[0-9]+ 例", reason):
        where, fix = "results.jsonl", "逐例补齐正确性和性能实测。"
        if op not in BACKFILL:
            fix += "仅在 team 尚无达标版本时可按 S3 提交部分实测。"
    elif re.fullmatch(r"S4 未达到目标，平均 M[BF]U [0-9]+\.[0-9]{3}%，目标 [0-9]+(?:\.[0-9]+)?%", reason):
        category = "实测未达标"
        where, fix = "results.jsonl", "保留本轮真实成绩，继续优化并复测全部用例。"
        if op not in BACKFILL:
            fix += "仅在 team 尚无达标版本时可改为 optimization（S3）提交。"
    elif (match := re.fullmatch(
            r"(submission\.json|environment\.json|results\.jsonl|experience\.md)"
            r"(?: 第 [0-9]+ 行)?(?:第 [0-9]+ 列的 JSON 格式错误| 必须使用 UTF-8 编码| 必须是 JSON 对象| 缺少必填字段 (\w+))",
            reason)):
        where, key = match.groups()
        if key:
            if key not in FIELDS:
                reason = reason.removesuffix(" " + key)
            fix = "对照阶段规则补齐该字段。测量相关字段须取自原始记录，无法追溯时重新测试。"
        elif "UTF-8" in reason:
            fix = "将文件按 UTF-8 和 LF 换行保存，再复查。"
        else:
            fix = "核对引号、逗号和括号。JSON 顶层须为对象，JSONL 每行只写一个完整对象。"
    else:
        reason = "无法核验提交内容"
        where, fix = "submission/", "核对必填字段、数据类型、UTF-8 编码和 JSON 格式。若本地通过，请检查最新工作流日志。"

    if op in BACKFILL:
        fix += (f"\n\n[历史补交规则]({REPO}/blob/team/docs/guides/stages.md#历史达标算子补交)要求 S4。"
                "若测试标准变化导致无法达标，请在 PR 说明新旧口径、对应证据和缺口，交维护者逐项确认。")
    location = f"`{where}`"
    if cid:
        location += f" · 用例 `{cid}`"
        fix += f"\n\n查看用例要求可执行 `{cmd} --describe --case {cid}`。"
    version = sha if re.fullmatch("[a-f0-9]{40}", sha) else "team"
    root = f"{REPO}/tree/{version}/operators/{op}/submission"
    return DIVIDER.join((
        f"**{op} · 审核未通过 · 未合并**\n\n"
        f"**{category}**　{reason}。\n\n**位置**　[提交目录]({root}) · {location}",
        f"**修改建议**　{fix}",
        f"{retry}\n\n```bash\n{submit}\n```",
    ))

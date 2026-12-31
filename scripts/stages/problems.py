"""One visible PR section, captured at squash time. No executable contributor input."""
import re

# The topic selects who can investigate it. It does not establish a root cause.
TOPICS = {
    "整块搬运": "编译器 · 对照地址步长和生成的 DMA 指令",
    "流水同步": "编译器 · 对照同步指令与依赖，验证能否减少等待",
    "向量转换": "编译器 · 核对向量宽度、转换指令与数值边界",
    "分桶统计": "共用原语 · 验证直方图或分桶能否减少整行扫描",
    "归约": "共用原语 · 对比分块归约、尾块处理和同步代价",
    "片上容量": "算子 · 核算工作区与分块大小，再核对分配结果",
    "启动开销": "算子 · 同卡测空内核和最小搬运，核对小用例预算",
    "并行调度": "算子 · 对比并行拆分、尾波与跨核等待",
    "计算受限": "算子 · 核对计算量、访存量及性能上限",
    "验收口径": "项目组 · 核对指标、官方用例和计时边界",
    "环境": "环境 · 核对设备、版本和最小复现",
    "正确性": "算子 · 保留失败输入，先对齐参考结果",
    "其他": "项目组 · 人工分流",
}
HEADER = "## 问题反馈"
TEMPLATE_ROW = "- 主题 | 状态 | 官方 case_id 或算子级 | 现象及证据 | 已试及结果 | 所需支持或下一步"
STAMP = "算子问题 v1 · "


class ProblemError(ValueError):
    """Only fixed explanations, safe for the reviewer's public reply."""


class ProblemTemplateError(ProblemError):
    """A required part of the PR body is still missing."""


def parse_problems(body, cases, required=False):
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", body or "", flags=re.S)
    text = re.sub(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[ \t]*\r?$|\Z)", "", text)
    lines = [s.rstrip() for s in text.splitlines() if s.strip()]
    headers = lines.count(HEADER)
    if not headers:
        raise ProblemTemplateError("PR 正文缺少独立的二级标题「问题反馈」")
    if headers > 1:
        raise ProblemError("PR 正文只允许一个「问题反馈」标题")
    entries = []
    for line in lines[lines.index(HEADER)+1:]:
        if line.startswith(("## ", "# ")):
            break
        entries.append(line)
    if entries == ["- 暂无"]:
        if required:
            raise ProblemTemplateError("阻塞、用例失败或 S3 尚未全量达标时须说明具体问题，可标待验证")
        return []
    if not entries:
        raise ProblemTemplateError("「问题反馈」下面还没有内容")
    if len(entries) > 5:
        raise ProblemError("问题反馈最多写 5 条")
    problems = []
    for i, line in enumerate(entries, 1):
        parts = [s.strip() for s in line[2:].split("|")]
        if not line.startswith("- ") or len(parts) != 6:
            raise ProblemError(f"问题反馈第 {i} 条须以短横线和空格开头，六栏用半角竖线分隔")
        topic, state, case, *facts = parts
        if (topic in ("", "主题") or state in ("", "状态") or case in ("", "官方 case_id 或算子级") or
                any(not s or re.search(r"待填|TODO|现象及证据|已试及结果|所需支持或下一步", s, re.I) for s in facts)):
            raise ProblemTemplateError(f"问题反馈第 {i} 条仍有模板占位或空栏，请填入实际内容")
        if topic not in TOPICS or state not in ("已复现", "待验证"):
            raise ProblemError(f"问题反馈第 {i} 条须选用指南中的主题和状态（已复现或待验证）")
        if any(p[0] == topic for p in problems):
            raise ProblemError("问题反馈的同一主题请合并为一条，选一个代表用例")
        if case != "算子级" and case not in cases:
            raise ProblemError(f"问题反馈第 {i} 条请填该算子当前用例的 case_id 或「算子级」")
        if any(not 4 <= len(s) <= 160 or not s.isprintable() or
               re.search(r"[@<>\x60]|https?://", s, re.I)
               for s in facts):
            raise ProblemError(f"问题反馈第 {i} 条后三栏各写 4 至 160 字纯文本，去掉链接和提及")
        problems.append(parts)
    return problems


def review_problems(body, row, results, cases):
    required = (row["status"] == "blocked" or any(r["status"] == "failed" for r in results.values())
                or row["stage"] == "optimization" and (row["score"] is None or row["score"] < row["target"]))
    return parse_problems(body, cases, required)


def snapshot(route, problems, *, case_set=None):
    entries = "\n".join("- " + " | ".join(p) for p in problems) or "- 暂无"
    profile = f" · {case_set}" if case_set is not None else ""
    return f"{STAMP}{route}{profile}\n\n{HEADER}\n{entries}"

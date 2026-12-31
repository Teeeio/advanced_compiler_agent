"""Static, self-contained SVG from the same validated records as the case table."""
import math
import re
from html import escape
from xml.etree import ElementTree

from check import BACKFILL, development_cases
from report import excerpt, note_parts, percent, stage

INK, DIM, BLUE, GREEN, AMBER = "#122744", "#50647f", "#3466dc", "#00836a", "#ad4b0d"


def overview_svg(row, results):
    op, metric, goal, score = (row[k] for k in ("operator", "metric", "target", "score"))
    case_set = row.get("case_set")
    cases = development_cases(op, case_set)
    values = {cid: r[metric.lower() + "_pct"] for cid, r in results.items() if r["status"] == "measured"}
    ranked = sorted(values, key=values.get)
    pending = [cid for cid in cases if cid not in values]
    total = len(cases)
    # A compact strip covers the entire catalog even for operators with hundreds of cases.
    shown = ranked + pending
    if total > 12:
        shown = ranked[:6] + ranked[6:][-3:] + pending[:3]
    scale = max(100, math.ceil(max(values.values(), default=0) / 10) * 10)
    notes = note_parts(row)
    y0 = 323 + (math.ceil(total / 70) * 14 + 14 if total > 12 else 0)
    foot = y0 + len(shown) * 32 + 15
    height = foot + len(notes) * 29 + 84
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
           f'viewBox="0 0 1120 {height}" font-family="Segoe UI,Microsoft YaHei,PingFang SC,sans-serif">',
           f'<title>{op} · {metric} {percent(score)} · {len(values)}/{total}</title>']

    def rect(x, y, width, h, color, radius=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{h}" fill="{color}" rx="{radius}"/>')

    def text(x, y, value, size=15, color=INK, bold=False, anchor="start"):
        plain = re.sub(r"[^\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", " ", str(value))
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{600 if bold else 400}" text-anchor="{anchor}">{escape(plain)}</text>')

    def color(value):
        return GREEN if value >= goal else BLUE

    rect(0, 0, 1120, height, "#ffffff")
    rect(0, 0, 1120, 6, BLUE)
    text(34, 48, op, 28, INK, True)
    text(1086, 43, f"{row['route']}   /   {stage(row)}", 16, DIM, True, "end")
    version = row.get("commit", "")[:12] or "本地预览"
    tag = "原 24 项 · 不计新增" if op in BACKFILL else "开发记录 · 非正式验收"
    text(34, 79, f"负责人  {excerpt(row['owner'], 26)}     /     {version}     {row.get('updated', '')}", 15, DIM)
    text(1086, 79, f"{tag}  /  {case_set}" if case_set else tag, 15, DIM, False, "end")
    rect(32, 98, 1056, 98, "#f1f5fb", 12)
    gap = None if score is None else score - goal
    numbers = [(f"全量平均 {metric}", percent(score) if score is not None else "待补齐", INK),
               (f"相对目标 {goal:g}% · 百分点", "—" if gap is None else f"{gap:+.3f}",
                DIM if gap is None else GREEN if gap >= 0 else AMBER),
               ("正确性通过", f"{row['passed']} / {total}", INK),
               ("性能已测", f"{len(values)} / {total}", INK)]
    for i, (label, value, fill) in enumerate(numbers):
        x = 58 + i * 267
        text(x, 130, label, 15, DIM)
        text(x, 173, value, 30, fill, True)
    if ranked:
        text(34, 230, f"已测最低  {percent(values[ranked[0]])}", 17, INK, True)
        text(245, 230, f"已测最高  {percent(values[ranked[-1]])}", 17, INK, True)
    else:
        text(34, 230, "暂无性能数据，未测用例不计零分", 17, DIM, True)
    text(1086, 230, f"按全量用例等权平均判定   /   目标 {goal:g}%", 15, DIM, False, "end")
    if total > 12:
        for i, cid in enumerate(cases):
            rect(34 + (i % 70) * 15, 249 + i // 70 * 14, 12, 10,
                 color(values[cid]) if cid in values else "#dce4ee", 2)
    desc = "低值、高值及缺测节选" if total > 12 else "旧交付用例" if case_set else "团队清单用例"
    text(34, y0 - 36, f"{desc}  ·  {len(shown)} / {total}", 15, DIM, True)
    text(520, y0 - 36, f"0 — {scale}%     竖线为目标，灰色为未测", 14, DIM)
    text(950, y0 - 36, metric, 14, DIM, True, "end")
    text(1086, y0 - 36, "耗时 μs", 14, DIM, True, "end")
    labels = {"verified": "仅验证", "failed": "失败", "skipped": "跳过", "unmeasured": "未测"}
    for i, cid in enumerate(shown):
        y = y0 + 32 * i
        result = results.get(cid, {})
        text(34, y, cid, 13)
        rect(520, y - 11, 320, 10, "#e8eef6", 4)
        if cid in values:
            val = values[cid]
            rect(520, y - 11, 320 * val / scale, 10, color(val), 4)
            text(950, y, percent(val), 15, color(val), True, "end")
            text(1086, y, f"{result['latency_ms'] * 1000:.3f}", 14, DIM, False, "end")
        else:
            text(950, y, labels.get(result.get("status"), "未提交"), 14, DIM, False, "end")
            text(1086, y, "—", 14, DIM, False, "end")
        rect(520 + 320 * goal / scale - 1, y - 15, 2, 18, INK)
    rect(32, foot, 1056, 1, "#dce4ee")
    for i, (label, body) in enumerate(notes):
        text(34, foot + 31 + 29 * i, label, 15, AMBER if label == "瓶颈" else BLUE, True)
        text(111, foot + 31 + 29 * i, body, 15)
    text(34, height - 21, "自动摘录  /  完整输入、用例和经验见逐例报告。开发记录不替代正式验收。", 13, DIM)
    svg.append("</svg>")
    image = "\n".join(svg) + "\n"
    ElementTree.fromstring(image)
    return image

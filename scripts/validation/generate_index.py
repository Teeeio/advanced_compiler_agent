"""从算子清单生成仓库首页统计和两个索引。--check 只读，过期或数据缺失时失败。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LABEL = {"failed": "未达标", "exempt": "申报豁免", "direct": "申报直接达标"}
# 这些早期清单把两个指标写成了百分值，target 仍是比例。用逐例文件交叉核对。
LEGACY_PCT = {"FFTC2CFwdOp", "FusedTopKFwdOp", "MHCPreFwdOp", "MoEPrePermuteFwdOp"}


def metrics(folder, perf):
    if folder.name in LEGACY_PCT and "unit" not in perf:
        mean = json.loads((folder / "perf/per_case.json").read_text("utf-8"))["mean"]
        if any(perf[k] != mean[k + "_pct"] for k in ("mfu", "mbu")):
            raise ValueError(f"{folder.name} 历史单位无法核对，更新时请统一比例并标注 perf.unit: ratio")
        return perf["mfu"], perf["mbu"], True
    if perf.get("unit", "ratio") != "ratio":
        raise ValueError(f"{folder.name} 请使用 perf.unit: ratio")
    return perf["mfu"] * 100, perf["mbu"] * 100, False


def percent(value):
    return f"{value:.4f}".rstrip("0").rstrip(".") + "%"


def render(root):
    targets = json.loads((root / "docs/acceptance/mfu_targets.json").read_text("utf-8"))
    latest = {}
    for path in sorted((root / "reports/runs").glob("*/*")):
        if path.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.parent.name):
            latest[path.name] = path.parent.name
    rows = []
    for folder in sorted((root / "operators").iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        op = folder.name
        m = yaml.safe_load((folder / "MANIFEST.yaml").read_text("utf-8"))
        if m["op"] != op or not (folder / m["report"]).is_file():
            raise ValueError(f"{op} 清单名称或报告路径有误")
        rows.append((folder, m))
    if not rows:
        raise ValueError("没有可汇总的清单")
    counts = Counter(m["verdict"] for _, m in rows)
    summary = (
        "| 交付包 | 申报直接达标 | 申报豁免 | 申报未达标 |\n"
        "| ---: | ---: | ---: | ---: |\n"
        f"| **{len(rows)}** | {counts['direct']} | {counts['exempt']} | {counts['failed']} |"
    )
    overview = [
        "# 算子总表", "", "[首页](../README.md) · [未达标与豁免原因](gaps.md) · "
        "[复现方法](../docs/reproduce.md)", "", "<!-- REPORT_SUMMARY_START -->",
        summary, "<!-- REPORT_SUMMARY_END -->", "",
        "由 [generate_index.py](../scripts/validation/generate_index.py) 从清单生成。点击算子进入交付包。"
        "正确性列显示清单中的用例数与声明，零用例单列待核。精度与结论均为原申报，未做真机复验。"
        "归档链接指向该算子可用的最新日期目录，不代表最新验收结果。", "",
        "差值为清单 MFU 减[分类线](../docs/acceptance/performance.md)，单位为百分点。正值超线，零值压线。"
        "聚合方式和测量协议可能不同，逐例结果以原始记录为准。"
        "带 † 的历史清单已用 `perf/per_case.json` 的百分值字段核对单位。MBU 可因逻辑流量估算超过 100%。",
        "", "<!-- REPORT_TABLE_START -->",
        "| 算子 | 负责人 | 正确性 | 精度 | MFU / 线 | 差值 | MBU | 申报 | 证据 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    issues = [
        "# 未达标与豁免清单", "", "[全部算子](README.md) · [性能依据](../docs/acceptance/metrics.md)", "",
        "按清单申报分组，保留原始原因。申报豁免需另查同输入、同形状和同类型的 GPU 持平证据。"
        "本页不判定审批结果。由 [generate_index.py](../scripts/validation/generate_index.py) 生成。", "",
        "<!-- NONCOMPLIANT_START -->",
    ]
    groups = {"failed": [], "exempt": []}
    for folder, m in rows:
        op, verdict = folder.name, m["verdict"]
        prefix = f"../operators/{op}"
        mfu, mbu, legacy = metrics(folder, m["perf"])
        line = targets[m["category"]]
        corr = m["correctness"]
        status = "通过" if corr["pass"] else "未通过或未验"
        cases = f"{corr['cases']} 例 · {status}" if corr["cases"] else "0 例 · 待核"
        precision = "通过" if m["precision"]["pass"] else "未通过或未验"
        report = f"[报告]({prefix}/{m['report']})"
        archive = f" · [归档 {latest[op]}](runs/{latest[op]}/{op}/)" if op in latest else ""
        overview.append(
            f"| [{op}]({prefix}/){' †' if legacy else ''} | {m['owner']} | {cases} | {precision} | "
            f"{percent(mfu)} / {line}% | {mfu-line:+.4f} | {percent(mbu)} | {LABEL[verdict]} | "
            f"[清单]({prefix}/MANIFEST.yaml) · [数据]({prefix}/perf/) · {report}{archive} |"
        )
        if verdict in groups:
            reason = " ".join((m.get("reason") or "原因待补充").splitlines())
            groups[verdict].extend([f"### [{op}]({prefix}/) · {m['owner']}", "", reason, "",
                                    f"{report} · [性能记录]({prefix}/perf/)", ""])
    overview.append("<!-- REPORT_TABLE_END -->")
    for verdict, lines in groups.items():
        issues.extend([f"## {LABEL[verdict]} · {counts[verdict]} 项", "", *lines])
    issues.append("<!-- NONCOMPLIANT_END -->")
    readme = root / "README.md"
    before, section = readme.read_text("utf-8").split("<!-- INVENTORY_START -->")
    _, after = section.split("<!-- INVENTORY_END -->")
    return {
        readme: f"{before}<!-- INVENTORY_START -->\n\n{summary}\n\n<!-- INVENTORY_END -->{after}",
        root / "reports/README.md": "\n".join(overview) + "\n",
        root / "reports/gaps.md": "\n".join(issues) + "\n",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="检查生成结果，不写入文件")
    args = parser.parse_args()
    for path, content in render(ROOT).items():
        if path.exists() and path.read_text("utf-8") == content:
            continue
        if args.check:
            raise SystemExit(f"索引未同步 {path.relative_to(ROOT)}，请运行 python scripts/validation/generate_index.py")
        path.parent.mkdir(exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print("更新", path.relative_to(ROOT))
    print("交付清单与索引一致。未执行算子验收。")

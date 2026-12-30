#!/usr/bin/env python
"""检查历史交付包的清单字段和目录。测试执行与验收另见 docs/reproduce.md。"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:
    import yaml
except ImportError:
    print("[ERROR] 缺少 PyYAML：pip install pyyaml")
    sys.exit(1)

CATEGORIES = {"sparse_cv", "cv", "other"}
VERDICTS = {"direct", "exempt", "failed"}

REQUIRED_TOP = ["op", "owner", "category", "source_commit", "kernel_commit",
                "correctness", "precision", "perf", "verdict", "reason", "report"]
REQUIRED_DIRS = ["kernel", "tests", "precision", "perf"]


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isidentifier():
        print("用法: python scripts/validation/check_manifest.py <算子名>")
        sys.exit(1)

    op = sys.argv[1]
    op_dir = ROOT / "operators" / op
    errors = []

    mf_path = op_dir / "MANIFEST.yaml"
    if not mf_path.is_file():
        print(f"[FAIL] {op}: 缺少 MANIFEST.yaml")
        sys.exit(1)

    m = yaml.safe_load(mf_path.read_text("utf-8")) or {}
    if m.get("op") != op:
        errors.append("op 与目录名不一致")

    for key in REQUIRED_TOP:
        if key not in m:
            errors.append(f"MANIFEST 缺字段: {key}")

    if m.get("category") not in CATEGORIES:
        errors.append(f"category 非法: {m.get('category')}（应为 sparse_cv/cv/other）")
    if m.get("verdict") not in VERDICTS:
        errors.append(f"verdict 非法: {m.get('verdict')}（应为 direct/exempt/failed）")

    corr = m.get("correctness", {}) or {}
    prec = m.get("precision", {}) or {}
    perf = m.get("perf", {}) or {}

    if not isinstance(corr.get("pass"), bool):
        errors.append("correctness.pass 必须是 true/false")
    cases = corr.get("cases")
    if type(cases) is not int or cases < 0:
        errors.append("correctness.cases 必须是非负整数")
    if not isinstance(prec.get("pass"), bool):
        errors.append("precision.pass 必须是 true/false")
    if prec.get("metric") == "tileops":
        if not str(prec.get("evidence") or "").strip():
            errors.append("缺少 precision.evidence 原生比较记录位置")
    elif prec.get("metric") not in {"cos_sim", "rel_err"}:
        errors.append(f"precision.metric 非法: {prec.get('metric')}（新复测用 tileops）")
    for k in ("mfu", "mbu", "target"):
        if type(perf.get(k)) not in (int, float) or not math.isfinite(perf[k]):
            errors.append(f"perf.{k} 必须是有限数值")
    if not isinstance(perf.get("met"), bool):
        errors.append("perf.met 必须是 true/false")

    # 结论一致性
    if m.get("verdict") == "direct":
        if not (cases and corr.get("pass") and prec.get("pass") and perf.get("met")):
            errors.append("申报 direct 需有用例，且正确性、精度和性能均声明达标")
    elif not str(m.get("reason") or "").strip():
        errors.append("verdict 非 direct 时 reason 必填")

    # 文件齐全
    for d in REQUIRED_DIRS:
        if not (op_dir / d).is_dir():
            errors.append(f"缺目录: {d}/")
    report = (op_dir / (m.get("report") or "")).resolve()
    if not report.is_relative_to(op_dir) or not report.is_file():
        errors.append(f"缺验收报告: {m.get('report')}")

    if errors:
        print(f"[FAIL] {op} 校验未通过，共 {len(errors)} 项：")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"[结构检查] {op} 清单字段与目录齐全，未执行算子验收。")
    if not cases:
        print("[待核] 正确性记录为 0 例。")


if __name__ == "__main__":
    main()

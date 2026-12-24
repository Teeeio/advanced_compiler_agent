"""校验单算子实验输入，保留旧报告并支持逐例等权的开发测量。"""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = json.loads((ROOT / "docs/acceptance/mfu_targets.json").read_text("utf-8"))
KINDS = {"measurement": "本次测量", "historical_replay": "历史数据复算，未重新上卡"}
STATUS = {"paired": "可比", "failed": "失败", "skipped": "跳过", "unmeasured": "未测"}
LESSON = {"hypothesis": "假设", "action": "操作", "scope": "适用范围",
          "observation": "观察", "risks": "风险", "next_test": "下一次复验"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_text(data, fields):
    for field in fields:
        value = data.get(field)
        require(isinstance(value, str) and value.strip() and not re.search(r"<[^>]+>", value),
                f"{field} 缺失或含模板占位符")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def render(folder, root=ROOT):
    folder = folder.resolve()
    op = folder.parent.parent
    require(folder.parent.name == "experiments" and op.parent == root / "operators",
            "实验目录应为 operators/<算子>/experiments/<实验ID>")
    manifest = yaml.safe_load((op / "MANIFEST.yaml").read_text("utf-8"))
    exp = yaml.safe_load((folder / "experiment.yaml").read_text("utf-8"))
    env = json.loads((folder / "environment.json").read_text("utf-8"))
    lesson = yaml.safe_load((folder / "experience.yaml").read_text("utf-8"))
    require(all(isinstance(d, dict) for d in (manifest, exp, env, lesson)), "元数据应为对象")
    check_text(exp, ("operator", "id", "owner", "change", "correctness", "precision", "limitations"))
    require(exp["operator"] == op.name == manifest["op"] and exp["id"] == folder.name,
            "算子或实验 ID 与路径不一致")
    require(exp.get("kind") in KINDS, "kind 只允许 measurement 或 historical_replay")
    check_text(env, ("device", "cann", "driver", "torch", "torch_npu", "tilelang", "protocol",
                     "timing", "flops_basis", "bytes_basis"))
    for key in ("compute_peak_ops_s", "bandwidth_bytes_s"):
        require(positive(env.get(key)), f"{key} 必须是正数")
    for key in ("clock_locked", "exclusive"):
        require(type(env.get(key)) is bool, f"{key} 需填布尔值，未证实请填 false")
    require(lesson.get("status") == "pending_validation", "经验只能提交为 pending_validation")
    check_text(lesson, LESSON)

    sources = []
    for version in ("baseline", "candidate"):
        source = exp.get(version)
        require(isinstance(source, dict), f"缺少 {version} 版本")
        check_text(source, ("commit", "path"))
        require(re.fullmatch("[0-9a-f]{40}", source["commit"]), f"{version} 提交号须为 40 位")
        sources.append(source["path"])
    evidence = exp.get("evidence")
    require(isinstance(evidence, list) and evidence, "缺少原始证据")
    for path in sources + evidence:
        require(isinstance(path, str) and not Path(path).is_absolute()
                and (root / path).resolve().is_relative_to(root) and (root / path).is_file(),
                f"请指定仓库内的证据或源码文件 {path}")

    cases = exp.get("expected_cases")
    require(isinstance(cases, list) and cases and all(isinstance(c, str) and c.strip() for c in cases)
            and len(set(cases)) == len(cases), "expected_cases 需列出不重复的用例 ID")
    rows = {}
    for i, line in enumerate((folder / "results.jsonl").read_text("utf-8").splitlines(), 1):
        row = json.loads(line)
        require(isinstance(row, dict), f"第 {i} 行应为对象")
        check_text(row, ("case", "dtype"))
        case = row["case"]
        require(case in cases and case not in rows, f"用例重复或不在清单内 {case}")
        require(isinstance(row.get("shape"), list) and row["shape"], f"{case} 缺少形状")
        require(row.get("status") in STATUS, f"{case} 状态无效")
        a, b = row.get("baseline_us"), row.get("candidate_us")
        for samples in (a, b):
            require(isinstance(samples, list) and all(positive(t) for t in samples),
                    f"{case} 样本必须是有限正数数组，单位 µs")
        if row["status"] == "paired":
            require(len(a) == len(b) >= 3, f"{case} 两版样本数应相同且各至少 3 个")
            require(type(row.get("seed")) is int or (isinstance(row.get("input_sha256"), list)
                    and row["input_sha256"] and all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)
                    for h in row["input_sha256"])), f"{case} 缺少输入种子或摘要")
            require(positive(row.get("flops")) and positive(row.get("io_bytes")),
                    f"{case} 缺少操作量或字节数")
        else:
            check_text(row, ("reason",))
        rows[case] = row
    missing = set(cases) - rows.keys()
    require(not missing, f"漏报用例 {sorted(missing)}")

    metric = exp.get("mean_case_metric")
    require(metric in (None, "MBU", "MFU"), "mean_case_metric 应为 MBU 或 MFU")
    if metric:
        require(positive(exp.get("development_target_pct")), "请注明开发目标百分比")
    target = TARGET[manifest["category"]] if "950PR" in env["device"].upper() else None
    scores = []
    table, excluded = [], []
    faster = slower = over = samples = 0
    base = cand = flops = volume = 0

    def rates(ops, size, us):
        return ops * 1e8 / (us * env["compute_peak_ops_s"]), size * 1e8 / (us * env["bandwidth_bytes_s"])

    for case in cases:
        r = rows[case]
        if r["status"] != "paired":
            excluded.append(f"- `{case}` · {STATUS[r['status']]} · {r['reason']}")
            continue
        aggregate = mean if metric else median
        a, b = aggregate(r["baseline_us"]), aggregate(r["candidate_us"])
        base += a
        cand += b
        flops += r["flops"]
        volume += r["io_bytes"]
        samples += len(r["baseline_us"]) * 2
        faster += b < a
        slower += b > a
        if metric:
            index = 1 if metric == "MBU" else 0
            old, new = (rates(r["flops"], r["io_bytes"], us)[index] for us in (a, b))
            scores.append((old, new))
            table.append(f"| `{case}` | {r['shape']} · {r['dtype']} | {a:.3f} | {b:.3f} | "
                         f"{a/b:.3f}× | {old:.3f}% | {new:.3f}% | {new-old:+.3f} |")
            continue
        mfu, mbu = rates(r["flops"], r["io_bytes"], b)
        over += target is not None and mfu > target
        gap = f"{mfu - target:+.3f}" if target is not None else "—"
        table.append(f"| `{case}` | {r['shape']} · {r['dtype']} | {a:.3f} | {b:.3f} | "
                     f"{a/b:.3f}× | {mfu:.3f}% | {gap} | {mbu:.3f}% |")
    n = len(table)
    lines = [
        f"# {op.name} · {folder.name}", "",
        f"**{KINDS[exp['kind']]}**　{exp['owner']} · 经验待复验 · 未作正式验收", "",
        exp["change"], "", "## 性能对比", "",
        f"{len(cases)} 例中 {n} 例可比，共 {samples} 个可比样本。"
        f"{faster} 例加速，{slower} 例回退，{n-faster-slower} 例持平。", "",
    ]
    if metric and n:
        if not excluded:
            before, after = map(mean, zip(*scores))
            goal = exp["development_target_pct"]
            lines += [f"**等权平均 {metric}　{before:.4f}% → {after:.4f}%**，变化 {after-before:+.4f} 个百分点。"
                      f"开发目标为 {goal}%，候选减目标为 {after-goal:+.4f} 个百分点。", ""]
        else:
            lines += ["用例不完整，不计算整算子均值。", ""]
        lines += [
            "每例先取设备耗时的算术平均值，再计算利用率。完整清单内各例权重相同。", "",
            f"| 用例 | 形状与类型 | 基线 µs | 候选 µs | 加速比 | 基线 {metric} | 候选 {metric} | 变化（百分点） |",
            "|---|---|---:|---:|---:|---:|---:|---:|", *table, "",
        ]
    elif n:
        ma, ba = rates(flops, volume, base)
        mb, bb = rates(flops, volume, cand)
        lines += [
            "| 指标 | 基线 | 候选 |", "|---|---:|---:|",
            f"| 各例中位耗时之和 | {base:.3f} µs | {cand:.3f} µs |",
            f"| MFU | {ma:.3f}% | {mb:.3f}% |", f"| MBU | {ba:.3f}% | {bb:.3f}% |", "",
            f"**整体加速比 {base/cand:.3f}×**。基线总耗时除以候选总耗时。"
            "两项利用率按总操作量和总字节数除以对应峰值与总耗时的乘积计算。", "",
            (f"950PR 分类线为 **MFU > {target}%**。候选汇总值与线相差 **{mb-target:+.3f} 个百分点**，"
             f"逐例超过该线的有 **{over}/{n}** 例。" if target is not None else
             "当前机型不套用 950PR 验收线。"), "",
            "| 用例 | 形状与类型 | 基线 µs | 候选 µs | 加速比 | 候选 MFU | 差值（百分点） | 候选 MBU |",
            "|---|---|---:|---:|---:|---:|---:|---:|", *table, "",
        ]
    if excluded:
        lines += ["### 未计入对比的用例", "", *excluded, ""]
    lines += [
        "## 验证与限制", "",
        f"- 正确性　{exp['correctness']}", f"- 精度　{exp['precision']}",
        f"- 限制　{exp['limitations']}", "", "## 测量条件", "",
        f"- {env['device']} · CANN {env['cann']} · Driver {env['driver']} · TileLang {env['tilelang']}"
        f" · torch {env['torch']} · torch-npu {env['torch_npu']}",
        f"- `{env['protocol']}` · {'已锁频' if env['clock_locked'] else '未证实锁频'}"
        f" · {'独占' if env['exclusive'] else '未证实独占'}。{env['timing']}",
        f"- MFU　{env['flops_basis']}（{env['compute_peak_ops_s']:,.0f} ops/s）",
        f"- MBU　{env['bytes_basis']}（{env['bandwidth_bytes_s']:,.0f} B/s）", "",
        "## 候选经验", "", *[f"- **{label}**　{lesson[k]}" for k, label in LESSON.items()], "",
        "## 源码与证据", "",
    ]
    for key, label in (("baseline", "基线"), ("candidate", "候选")):
        lines.append(f"- [{label}源码](../../../../{exp[key]['path']}) · `{exp[key]['commit']}`")
    lines += [f"- [{p}](../../../../{p})" for p in evidence]
    lines += ["", "[实验定义](experiment.yaml) · [记录](results.jsonl) · [环境](environment.json)"
              " · [经验](experience.yaml) · [提交规范](../../../../CONTRIBUTING.md)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = args.folder / "report.md"
    try:
        report.write_text(render(args.folder), encoding="utf-8", newline="\n")
        print("已生成", report)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))

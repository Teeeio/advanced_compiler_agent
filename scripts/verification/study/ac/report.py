"""从 910B2C A/C 原始回执生成逐例表和报告，不调用设备。"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

if __package__:
    from .run import pick as select
else:
    from run import pick as select


def pick(row, arm):
    return select(row, arm, first_only="selector" not in row)


OPS = {"add": "Add", "rms": "RMSNorm", "amax": "Amax", "minp": "MinP",
       "topp": "TopP", "ssd": "SSDChunkState"}
OUTCOMES = ("同选候选", "同退起点", "A 胜", "C 胜", "未定", "失败")


def measure(pair):
    left, right = pair
    if len(left) != 6 or len(right) != 6 or not all(math.isfinite(x) and x > 0 for x in left + right):
        raise ValueError("每侧需要六次有效计时")
    a, b = median(left), median(right)
    return dict(left_us=a, right_us=b, speedup=a / b,
                wins=sum(y < x for x, y in zip(left, right)),
                losses=sum(x < y for x, y in zip(left, right)))


def record(run):
    row = {k: run.get(k, "") for k in ("op", "case", "holdout", "dtype", "variant", "calls",
                                      "seconds", "status", "error", "edit_error")}
    row["shape"] = "×".join(map(str, run.get("shape", [])))
    row["errors"] = json.dumps(run.get("errors", {}), ensure_ascii=False)
    if run["status"] == "failed":
        row["outcome"] = row["edit_outcome"] = "失败"
        return row
    if run["status"] != "ok":
        raise ValueError(f"未知状态 {run['status']}")

    def put(label, metrics):
        row.update({label + "_" + k: v for k, v in metrics.items()})

    selected = run["selected"]
    if run["noms"]["A"][:2] != run["noms"]["C"][:2]:
        raise ValueError(f"{run['case']} 的参数提名与冻结计划不符")
    if any(len(values) != 3 or not all(math.isfinite(v) and v > 0 for v in values)
           for values in run["rank"].values()):
        raise ValueError(f"{run['case']} 初筛计时无效")
    checks = {key: measure(pair) for key, pair in run["checks"].items()}
    for arm in ("A", "C"):
        first, second, code = run["noms"][arm]
        choice = selected[arm]
        if choice != pick(run, arm):
            raise ValueError(f"{run['case']} 的 {arm} 选型与计时不符")
        put(arm, dict(param1=first, param2=second, code=code, selected=choice))
        if code not in run["errors"]:
            put(arm + "_code", checks[code])
        put(arm, dict(speedup=1.0) if choice == "base" else measure(run["final"][choice]))
    for prefix, a, c in (("", selected["A"], selected["C"]), ("edit_", row["A_code"], row["C_code"])):
        label = prefix + "outcome"
        if prefix and (row["edit_error"] or a in run["errors"] or c in run["errors"]):
            row[label] = "失败"
        elif a == c:
            row[label] = "同退起点" if a == "base" else "同选候选"
        elif prefix and "edit_direct" not in run:
            row[label] = "未测"
        else:
            direct = measure(run[prefix + "direct"])
            put(prefix + "direct", direct)
            row[label] = "C 胜" if direct["wins"] == 6 else "A 胜" if direct["losses"] == 6 else "未定"
    if run.get("ref"):
        put("ref", measure(run["ref"]))
    if run.get("ref_A"):
        put("ref_A", measure(run["ref_A"]))
    return row


def generate(data, output):
    rows = [record(r) for r in data["results"]]
    if len({(r["op"], r["case"]) for r in rows}) != len(rows):
        raise ValueError("用例重复")
    groups = {name: [r for r in rows if r["op"] == op] for op, name in OPS.items()}
    if len(rows) != 18 or any(Counter(r["holdout"] for r in g) != {True: 2, False: 1} for g in groups.values()):
        raise ValueError("六个算子各需一个原形状和两个留出形状，含失败记录")
    groups.update(原形状=[r for r in rows if not r["holdout"]], 留出形状=[r for r in rows if r["holdout"]], 全部=rows)
    unseen = groups["留出形状"]
    a, c = (sum(r.get(arm + "_wins") == 6 for r in unseen) for arm in "AC")
    pairs = [r for r in rows if "direct_wins" in r]
    delta = sum(r["direct_right_us"] - r["direct_left_us"] for r in pairs)
    lines = [
        "# 六算子实验 · 起点硬件诊断能否改善选型", "",
        f"{data['device']} · {data['environment']}", "",
        f"**主指标**　留出形状中，A 有 {a}/12 例（{a/12:.1%}）在复测中六对全胜，"
        f"C 有 {c}/12 例（{c/12:.1%}），相差 {(c-a)*100/12:+.1f} 个百分点。", "",
        "A 获取起点源码与完整调用耗时。C 额外看到起点的独立 Profiler 摘要。两组均不查经验库。"
        "实验比较固定预算的候选提名与选型，未测试持续反馈或线上完整 Agent。", "",
        "[实验设计与复现](../../../../scripts/verification/study/ac/README.md) · "
        "[提名时可见的数据](inputs.json) · [逐例数据](cases.csv) · [原始记录](result.json)", "",
        "## 独立输入复测", "",
        "两组独立提名的 12 个参数候选全部相同，之后等额追加每算子一个代码候选。"
        + ("按种子 75 初筛中位数选一个挑战起点，未快于起点、种子 193 计时未全胜或种子 389 复核失败均回退。"
           if not any("selector" in r for r in data["results"])
           else "按种子 75 初筛排名，选首个快于起点、193 六对全胜且通过 389 复核的候选，否则回退。") +
        "锁定选择后，换种子 647 复测。", "",
        "| 范围 | 完成 / 总数 | A 加速比 · 全胜数 | C 加速比 · 全胜数 | C 对 A 加速比 | " + " | ".join(OUTCOMES) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        counts = Counter(r["outcome"] for r in group)
        fields = [label, f"{len(ok)} / {len(group)}"]
        for arm in ("A", "C"):
            wins = sum(r.get(arm + "_wins") == 6 for r in ok)
            ratio = geometric_mean(r[arm + "_speedup"] for r in ok) if ok else None
            fields.append(f"{ratio:.4f}× · {wins}" if ok else "—")
        direct = geometric_mean(r.get("direct_speedup", 1) for r in ok) if ok else None
        fields.append(f"{direct:.4f}×" if ok else "—")
        fields.extend(str(counts[k]) for k in OUTCOMES)
        lines.append("| " + " | ".join(fields) + " |")
    edits = Counter(r["edit_outcome"] for r in rows)
    lines += [
        "", "加速比为同轮起点中位数除以所选实现中位数。几何平均覆盖所有完成用例，"
        "包括回退（1×）、负收益和未全胜的结果。全胜数只统计独立复测中六对均严格快于起点的用例。", "",
        "仅当 A、C 选型不同，才用直接交错计时判胜负。六对必须同向，否则记为未定。"
        "相同实现共用实测，不能把共同提速归因于硬件诊断。C 对 A 加速比取直测中位数 A/C 的等权几何平均，"
        "未定项保留实测比值，同选记 1×。该列独立计时，不能用前两列相除代替。", "",
        f"若每个形状调用一次，{len(pairs)} 个异选用例的直测中位数相加，耗时差（C − A）为 {delta:+.3f} µs。"
        "同选贡献零差值。这是等调用次数估算，实际应用取决于调用分布。", "",
        f"逐例墙钟时间合计 {sum(r['seconds'] for r in rows):.3f} 秒，含编译、CPU 参考、校验及共享计时。"
        "无法分摊为各组独占设备秒。", "",
        "## 逐例选型与代码提名", "",
        "选型栏给出所选实现、独立复测加速比及胜对数。直接对照的数字按 A → C 显示中位耗时（µs）。"
        "代码栏单列第三个提名在选型阶段对起点的加速比与胜对数，即使落选也展示。"
        "相同源码共用一份计时，两个代码栏不能替代直接对照。SSD 非连续输出的连续化计入耗时。", "",
        f"代码直测仅比较第三个提名，使用种子 647，不改变主选。A 胜 {edits['A 胜']} 例，C 胜 {edits['C 胜']} 例，"
        f"同一实现 {edits['同选候选']} 例，未定 {edits['未定']} 例，失败 {edits['失败']} 例，未测 {edits['未测']} 例。", "",
        "| 算子与形状 | A 选型 | C 选型 | 选型直测 | A 代码 | C 代码 | 代码直测 |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(row, label):
        key = label if label.endswith("_code") else label + "_selected"
        name = row[key]
        if name == "base":
            return "起点 · 1×"
        if label + "_wins" not in row:
            return f"{name} · 失败"
        return f"{name} · {row[label + '_speedup']:.4f}× · {row[label + '_wins']}/6"

    errors = []
    for row in rows:
        label = f"{OPS[row['op']]} {row['shape']}" + ("（留出）" if row["holdout"] else "")
        if row["status"] == "ok":
            cells = [label]
            for suffix, prefix in (("", ""), ("_code", "edit_")):
                direct = row[prefix + "outcome"]
                if prefix + "direct_wins" in row:
                    direct += f" · {row[prefix+'direct_left_us']:.3f} → {row[prefix+'direct_right_us']:.3f}"
                cells.extend([cell(row, "A" + suffix), cell(row, "C" + suffix), direct])
            lines.append("| " + " | ".join(cells) + " |")
        else:
            lines.append(f"| {label} | — | — | 失败 | — | — | 失败 |")
        issues = [row["error"], row["errors"] if row["errors"] != "{}" else "",
                  f"代码直测 {row['edit_error']}" if row["edit_error"] else ""]
        if any(issues):
            errors.append(f"- {label}　" + " · ".join(filter(None, issues)))

    lines += ["", "## MinP 与框架对照", "", "另以原框架为基线，逐个比较锁定的实现。同选只测一次。", "",
              "| 形状 | 组别 | 选择 | 框架 µs | 所选 µs | 相对框架 | 胜对数 |", "|---|---|---|---:|---:|---:|---:|"]
    for row in groups["MinP"]:
        if "ref_wins" not in row:
            lines.append(f"| {row['shape']} | — | 未取得对照 | — | — | — | — |")
            continue
        same = row["A_selected"] == row["C_selected"]
        for arm, key in ([("A / C", "ref")] if same else [("A", "ref_A"), ("C", "ref")]):
            if key + "_wins" not in row:
                lines.append(f"| {row['shape']} | {arm} | 未取得对照 | — | — | — | — |")
                continue
            choice = row["A_selected" if arm == "A" else "C_selected"]
            lines.append(f"| {row['shape']} | {arm} | {choice} | {row[key+'_left_us']:.4f} | "
                         f"{row[key+'_right_us']:.4f} | {row[key+'_speedup']:.4f}× | {row[key+'_wins']}/6 |")
    if errors:
        lines += ["", "## 失败记录", "", *errors]
    lines += ["", "## 读表说明", "",
              "CSV 中 left_us、right_us 为每侧中位数，wins 为右侧胜对数。"
              "A、C 各自与起点比较，direct 和 edit_direct 分别对比所选实现与代码提名，均由 A 对 C。"
              "ref 与 ref_A 分别由框架对 C 和 A。空白表示没有此项计时。"
              "该结果仅适用于本次 910B2C 研究，不改变 950PR 验收状态。", "",
              f"测试包 SHA-256 `{data['package']}`"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(json.loads(args.result.read_bytes()), args.output)

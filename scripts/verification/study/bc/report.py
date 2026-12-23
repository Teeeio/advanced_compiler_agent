"""从 910B2C 的 B/C 复验回执生成逐例表和中文报告，无需访问设备。"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

if __package__:
    from ..ac.report import OPS, measure
    from ..ac.run import pick
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ac.report import OPS, measure
    from ac.run import pick

OUTCOMES = ("B 胜", "C 胜", "同选", "未定", "失败")


def record(run):
    row = {k: run.get(k, "") for k in ("op", "case", "holdout", "dtype", "variant", "calls",
                                      "seconds", "status", "error")}
    row["shape"] = "×".join(map(str, run.get("shape", [])))
    row["errors"] = json.dumps(run.get("errors", {}), ensure_ascii=False)
    if run["status"] == "failed":
        row["outcome"] = "失败"
        return row
    if run["status"] != "ok":
        raise ValueError(f"未知状态 {run['status']}")

    def put(label, metrics):
        row.update({label + "_" + k: v for k, v in metrics.items()})

    if any(len(values) != 3 or not all(math.isfinite(v) and v > 0 for v in values)
           for values in run["rank"].values()):
        raise ValueError(f"{run['case']} 初筛计时无效")
    for pair in run["checks"].values():
        measure(pair)
    for arm in "BC":
        noms, choice = run["noms"][arm], run["selected"][arm]
        if len(noms) != 3 or choice != pick(run, arm):
            raise ValueError(f"{run['case']} 的 {arm} 提名或选型与规则不符")
        order = sorted((k for k in noms if k in run["rank"]), key=lambda k: median(run["rank"][k]))
        put(arm, dict(noms=" ".join(noms), selected=choice, first=order[0] if order else "",
                      rank=order.index(choice) + 1 if choice != "base" else ""))
        put(arm, dict(speedup=1.0) if choice == "base" else measure(run["final"][choice]))
    if row["B_selected"] == row["C_selected"]:
        row.update(outcome="同选", direct_speedup=1.0, delta_us=0.0)
    else:
        # 设备保存 B、C。报告按 C → B 展示，右侧胜对数为 B 胜。
        direct = measure(run["direct"][::-1])
        put("direct", direct)
        put("confirm", measure(run["confirm"][::-1]))
        row["delta_us"] = direct["right_us"] - direct["left_us"]
        row["outcome"] = "B 胜" if direct["wins"] == 6 else "C 胜" if direct["losses"] == 6 else "未定"
    for key in ("ref", "ref_B"):
        if key in run:
            put(key, measure(run[key]))
    return row


def generate(data, output):
    rows = [record(r) for r in data["results"]]
    groups = {name: [r for r in rows if r["op"] == op] for op, name in OPS.items()}
    if len(rows) != 18 or any(Counter(r["holdout"] for r in g) != {True: 2, False: 1} for g in groups.values()):
        raise ValueError("六个算子各需一个原形状和两个留出形状，含失败记录")
    if len({(r["op"], r["case"]) for r in rows}) != len(rows):
        raise ValueError("用例重复")
    unseen = [r for r in rows if r["holdout"]]
    groups.update(原形状=[r for r in rows if not r["holdout"]], 留出形状=unseen, 全部=rows)
    b, c = (sum(r.get(arm + "_wins") == 6 for r in unseen) for arm in "BC")
    ok_rows = [r for r in rows if r["status"] == "ok"]
    both = [OPS[r["op"]] + " " + r["shape"] for r in ok_rows
            if r.get("direct_wins") == r.get("confirm_wins") == 6]
    lines = [
        "# 六算子 B/C 对照实验 · 已发布经验对选型的影响", "",
        f"{data['device']} · {data['environment']}", "",
        f"**留出形状对起点六对全胜率**　C 为 {c}/12（{c/12:.1%}），B 为 {b}/12（{b/12:.1%}）。"
        f"B 相对 C 变化 {(b-c)*100/12:+.1f} 个百分点。回退和失败均保留在分母中。", "",
        "C 使用起点源码、完整调用计时和硬件诊断。B 额外使用已发布经验。"
        "每组每算子提名三个候选。两组都按初筛耗时从低到高选首个合格候选，无合格者退回起点。"
        f"锁定后换种子 {data['seeds'][-1]} 复测。", "",
        "## 独立输入复测", "",
        "两次均直接胜过 C 六对的 B 组选型为 " + ("、".join(both) or "无") + "。"
        "同选计为相同耗时。第二次只复测异选的实现，保留首次锁定的选择。", "",
        "| 范围 | 887 耗时变化 | 991 耗时变化 | 991 合计耗时差 |", "|---|---:|---:|---:|",
    ]
    for label, selected in (("全部", ok_rows), ("留出", [r for r in ok_rows if r["holdout"]])):
        if not selected:
            continue
        first = geometric_mean(1/r["direct_speedup"] for r in selected) - 1
        again = geometric_mean(1/r.get("confirm_speedup", 1) for r in selected) - 1
        delta = sum(r.get("confirm_right_us", 0) - r.get("confirm_left_us", 0) for r in selected)
        lines.append(f"| {label} | {first:+.2%} | {again:+.2%} | {delta:+.3f} µs |")
    lines += ["", "耗时变化为 B/C 的几何平均减 1，负数表示 B 更快。以下为 887 上的主对照。", "",
        "| 范围 | 完成 | C 加速比 · 全胜数 | B 加速比 · 全胜数 | B 对 C 加速比 | B − C（µs） | "
        + " | ".join(OUTCOMES) + " |",
        "|---|" + "---:|" * 10,
    ]
    for name, group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        counts = Counter(r["outcome"] for r in group)
        cells = [name, f"{len(ok)}/{len(group)}"]
        for arm in "CB":
            wins = sum(r.get(arm + "_wins") == 6 for r in ok)
            cells.append(f"{geometric_mean(r[arm+'_speedup'] for r in ok):.4f}× · {wins}" if ok else "—")
        cells.append(f"{geometric_mean(r['direct_speedup'] for r in ok):.4f}×" if ok else "—")
        cells.append(f"{sum(r['delta_us'] for r in ok):+.3f}" if ok else "—")
        cells.extend(str(counts[k]) for k in OUTCOMES)
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "", "各组加速比取同轮起点中位数除以所选实现中位数，回退记 1×。全胜要求六对均快于起点。"
        "异选时另行交错直测，B 对 C 加速比取 C 耗时中位数除以 B 耗时中位数。"
        "六对同向才判胜，未定保留实测比值。同选含共同退回起点，记 1×、零差值。", "",
        "加速比按完成用例等权取几何平均。耗时差按每个完成形状各调用一次合计，负值表示 B 节省时间。"
        "实际应用收益取决于调用分布。", "",
        "## 逐例选型与回退", "",
    ]
    for arm in "CB":
        recovered = sum((r.get(arm + "_rank") or 0) > 1 for r in rows)
        fallback = sum(r.get(arm + "_selected") == "base" for r in rows)
        lines.append(f"- {arm} 在 {recovered} 例中改选后续合格候选，{fallback} 例退回起点。")
    lines += ["", "选型栏依次为初筛名次、实现、对起点加速比和胜对数。直测栏按 C → B 列出中位耗时。", "",
              "| 算子与形状 | C 选型 | B 选型 | 直测（µs） | 结果 |", "|---|---|---|---:|---|"]
    errors = []
    for row in rows:
        label = f"{OPS[row['op']]} {row['shape'] or row['case']}" + ("（留出）" if row["holdout"] else "")
        cells = [label]
        for arm in "CB":
            choice = row.get(arm + "_selected")
            cells.append("—" if not choice else "回退起点 · 1×" if choice == "base" else
                         f"第 {row[arm+'_rank']} · {choice} · {row[arm+'_speedup']:.4f}× · {row[arm+'_wins']}/6")
        cells.append(f"{row['direct_left_us']:.3f} → {row['direct_right_us']:.3f}" if "direct_wins" in row else "—")
        lines.append("| " + " | ".join(cells + [row["outcome"]]) + " |")
        if row["error"] or row["errors"] != "{}":
            errors.append(f"- {label}　{row['error']} {row['errors']}")
    changed = [r for r in data["results"] if r.get("noms", {}).get("B") != r.get("noms", {}).get("C")]
    adopted = sum(r.get("B_selected") == "kbB" for r in rows)
    better = sum("edit_direct" in r and measure(r["edit_direct"][::-1])["wins"] == 6 for r in changed)
    lines += ["", "## 异选复测和替换项对照", "",
              f"两组在 {len(changed)} 个形状上的提名不同，新提名 kbB 有 {better} 例对被替换项六对全胜，"
              f"最终入选 {adopted} 例。对被替换项的加速不能计作对 C 最终选型的加速。", "",
              "只对异选用例换种子 991、反转计时顺序验证。另在 887 比较被替换的候选和新提名，即使落选也计时。"
              "两项均不改变锁定的结果。下表按 C → B 列出中位数和 B 的胜对数。", "",
              "| 用例 | 991 所选实现（µs） | 887 替换项（µs） |", "|---|---:|---:|"]
    for r in data["results"]:
        if r["status"] != "ok":
            continue
        label = OPS[r["op"]] + " " + "×".join(map(str, r["shape"]))
        cells = [label]
        for key in ("confirm", "edit_direct"):
            if key in r:
                m = measure(r[key][::-1])
                cells.append(f"{m['left_us']:.3f} → {m['right_us']:.3f} · {m['wins']}/6")
            else:
                cells.append(r.get("edit_error", "—") if key == "edit_direct" else "—")
        if cells[1:] != ["—", "—"]:
            lines.append("| " + " | ".join(cells) + " |")
    for r in data["results"]:
        if "rescue" in r:
            recovery = measure(r["rescue"])
            lines.extend(["", f"TopP 16 行额外复测 #32 的次选 w768。起点 {recovery['left_us']:.3f} µs，"
                          f"w768 为 {recovery['right_us']:.3f} µs，胜 {recovery['wins']}/6 对。"])
    lines += ["", "## MinP 与框架对照", "", "| 形状 | 组别 | 选择 | 框架 µs | 所选 µs | 加速比 | 胜对数 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in groups["MinP"]:
        same = row.get("B_selected") == row.get("C_selected")
        for arm, key in ([("C / B", "ref")] if same else [("C", "ref"), ("B", "ref_B")]):
            if key + "_wins" not in row:
                lines.append(f"| {row['shape']} | {arm} | 未测 | — | — | — | — |")
                continue
            lines.append(f"| {row['shape']} | {arm} | {row[arm[0]+'_selected']} | {row[key+'_left_us']:.3f} | "
                         f"{row[key+'_right_us']:.3f} | {row[key+'_speedup']:.4f}× | {row[key+'_wins']}/6 |")
    if errors:
        lines += ["", "## 失败记录", "", *errors]
    lines += ["", "[实验与复现](../../../../scripts/verification/study/bc/README.md) · [检索结果](facts.json) · [逐例数据](cases.csv) · [原始回执](result.json)", "",
              "原始 direct、confirm 和 edit_direct 按 B、C 存储，CSV 的 direct_left_us 和 direct_right_us 按 C、B 展示，"
              "direct_wins 为 B 胜对数。ref 比较框架和 C，同选时共用。ref_B 为异选时框架和 B 的比较。"
              "本轮结果仅限 910B2C，不改变 950PR 验收状态。", "", f"测试包 SHA-256 {data['package']}"]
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

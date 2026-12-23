"""从 910B2C 的 D、B、A 实测回执重放选型并生成对照表。"""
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
    from . import feedback, pack
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from study.ac.report import OPS, measure
    from study.ac.run import pick
    from study.db import feedback, pack


def record(run):
    row = {k: run.get(k, "") for k in ("op", "case", "holdout", "dtype", "variant", "calls",
                                      "seconds", "status", "error")}
    row["shape"] = "×".join(map(str, run.get("shape", [])))
    row["label"] = OPS[row["op"]] + " " + (row["shape"] or row["case"]) + ("（留出）" if row["holdout"] else "")
    row["errors"] = json.dumps(run.get("errors", {}), ensure_ascii=False)
    if row["status"] == "failed":
        return row
    if row["status"] != "ok":
        raise ValueError(f"未知状态 {row['status']}")

    def put(prefix, values):
        row.update({prefix + "_" + k: v for k, v in values.items()})

    if any(len(xs) != 3 or not all(math.isfinite(x) and x > 0 for x in xs) for xs in run["rank"].values()):
        raise ValueError(f"{row['label']} 的初筛计时无效")
    for pair in run["checks"].values():
        measure(pair)
    chosen = dict(run["selected"], P=run["protected"])
    if chosen["B"] != chosen["D"]:
        put("guard", measure(run["guard"]))
    retained = chosen["D"] if row.get("guard_wins") == 6 else chosen["B"]
    if chosen["P"] != retained:
        raise ValueError(f"{row['label']} 的保护结果与独立准入计时不符")
    for arm in "ABD":
        noms = run["noms"][arm]
        if len(noms) != 3 or chosen[arm] != pick(run, arm):
            raise ValueError(f"{row['label']} 的 {arm} 提名或选型与规则不符")
        row[arm + "_noms"] = " ".join(noms)
    for arm, key in chosen.items():
        row[arm + "_selected"] = key
        put(arm, dict(speedup=1.0) if key == "base" else measure(run["final"][key]))
        if run["op"] == "minp":
            put(arm + "_ref", measure(run["ref"][key]))

    # 原始数组按键名字母顺序排列。保护后复用已锁定实现的直测，不从各自起点推算。
    for phase in ("direct", "confirm"):
        for pair in ("BD", "AD", "AB", "BP", "AP"):
            left, right = pair
            if chosen[left] == chosen[right]:
                m = dict(outcome="同选", speedup=1.0, delta_us=0.0)
            else:
                source = pair
                if right == "P":
                    source = left + ("B" if chosen["P"] == chosen["B"] else "D")
                m = measure(run[phase][source])
                m["delta_us"] = m["right_us"] - m["left_us"]
                m["outcome"] = "胜" if m["wins"] == 6 else "负" if m["losses"] == 6 else "未定"
            put(phase + "_" + pair, m)
    row["kb_status"] = "pending_validation"
    row["D_vs_B"] = ("same" if chosen["D"] == chosen["B"] else
                     "repeat_win" if row["direct_BD_wins"] == row["confirm_BD_wins"] == 6 else
                     "repeat_loss" if row["direct_BD_losses"] == row["confirm_BD_losses"] == 6 else "unresolved")
    return row


def replay(data):
    _, plan = pack.build()
    lines = ["## 原形状上的逐轮反馈", "",
             "每轮先比较当前实现与挑战者的四对 Event 中位耗时。下一轮根据采集到的最长任务及流水线指标选择方向。"
             "暂时领先只影响下一轮对手，最终选型另测。耗时单位为 µs。", "",
             "| 算子 | 轮 | 当前 → 挑战 | 选择依据 | Event | 最长任务 | 挑战者耗时最长的任务 | 暂时替换 |",
             "|---|---:|---|---|---:|---:|---|---|"]
    reasons = {"published-context": "历史提名", "pipeline": "硬件反馈", "restore": "恢复备选",
               "other-axis": "另一个方向", "changed-pipeline": "指标变化", "rejected": "跳过失败项"}
    for op, spec in plan.items():
        steps = data["feedback"][op]
        names = [s["key"] for s in steps]
        if len(set(names)) != 3 or len(steps) != 3:
            raise ValueError(f"{op} 需要三次不同提名")
        incumbent = "base"
        for i, s in enumerate(steps):
            if (s["key"], s["reason"]) != feedback.propose(op, spec, steps[:i]) or s["incumbent"] != incumbent:
                raise ValueError(f"{op} 第 {i+1} 轮反馈不符")
            event = peak = task = "—"
            advance = False
            if "error" not in s:
                x, y = s["event"]
                if len(x) != 4 or len(y) != 4 or not all(math.isfinite(t) and t > 0 for t in x+y):
                    raise ValueError("反馈采样不完整")
                advance = median(y) < median(x) and sum(b < a for a, b in zip(x, y)) >= 3
                event = f"{median(x):.3f} → {median(y):.3f}"
                peak = " → ".join(f"{s['profile'][k]['longest_us']:.3f}" for k in ("baseline", "candidate"))
                task = s["profile"]["candidate"]["op_type"]
            if s["advance"] != advance:
                raise ValueError(f"{op} 第 {i+1} 轮替换不符")
            verdict = s.get("error", "是" if advance else "否")
            lines.append(f"| {OPS[op]} | {i+1} | {incumbent} → {s['key']} | {reasons[s['reason']]} | "
                         f"{event} | {peak} | {task} | {verdict} |")
            if advance:
                incumbent = s["key"]
        spec["noms"]["D"] = names
    expected = {(op, s["case"] + (f"-holdout-{size}" if size else ""), bool(size))
                for op, s in plan.items() for size in [None, *s["hidden"]]}
    if {(r["op"], r["case"], r["holdout"]) for r in data["results"]} != expected:
        raise ValueError("用例与冻结清单不符")
    for r in data["results"]:
        if r["status"] == "ok" and r["noms"] != plan[r["op"]]["noms"]:
            raise ValueError(f"{r['case']} 与冻结提名不符")
    return lines


def generate(data, outdir):
    rows = [record(r) for r in data["results"]]
    groups = {name: [r for r in rows if r["op"] == op] for op, name in OPS.items()}
    if len(rows) != 18:
        raise ValueError("共需 18 例，含失败记录")
    history = replay(data)
    groups.update(原形状=[r for r in rows if not r["holdout"]], 留出形状=[r for r in rows if r["holdout"]], 全部=rows)
    ok = {name: [r for r in group if r["status"] == "ok"] for name, group in groups.items()}
    switched = sum(r["P_selected"] != r["B_selected"] for r in ok["全部"])
    retained = sum(r["P_selected"] != r["D_selected"] for r in ok["全部"])
    lines = [
        "# 六算子同卡实测 · 持续反馈与候选保护", "",
        f"{data['device']} · {data['environment']}", "",
        "A 使用源码和计时，B 增加起点硬件诊断与已发布经验，D 再根据实测反馈调整提名。"
        "P 表示启用保护后的选择。D 在种子 1069 上对 B 六对全胜才替换 B。"
        f"异选中采用 D 的有 {switched} 例，保留 B 的有 {retained} 例。", "",
        "## 对起点的独立复验", "",
        "每格给出加速比几何平均和对起点六对全胜率。加速比为起点中位耗时除以所选实现中位耗时，"
        "退回起点记 1×。全胜率以该组所有用例为分母，包含回退和失败。时间统计仅纳入完成用例。", "",
        "| 范围 | 完成 | A | B | D | P（保护后） |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        n = len(group)
        cells = [name, f"{len(ok[name])}/{n}"]
        for arm in "ABDP":
            count = sum(r.get(arm + "_wins") == 6 for r in group)
            avg = f"{geometric_mean(r[arm+'_speedup'] for r in ok[name]):.4f}×" if ok[name] else "—"
            cells.append(f"{avg} · {count}/{n}（{count/n:.1%}）")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## 同输入直接对照", "",
              "首测和复测分别使用种子 1201、1423。降幅为 1 减去所选实现与对照实现耗时比的几何平均，正数表示更快。"
              "耗时差按各形状调用一次汇总，负数表示节省时间。"
              "胜或负均要求六对严格同向，否则为未定。同选计 0% 和零差值。"
              "P 复用相应的 B 或 D 实测，未新增一次独立运行。"]
    for pair in ("BD", "AD", "BP", "AP", "AB"):
        lines += ["", f"### {pair[1]} 相对 {pair[0]}", "",
                  "| 范围 | 首测降幅 | 首测差 µs | 胜 / 负 / 同选 / 未定 | 复测降幅 | 复测差 µs | 胜 / 负 / 同选 / 未定 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, group in ok.items():
            cells = [name]
            for phase in ("direct", "confirm"):
                p = phase + "_" + pair
                counts = Counter(r[p + "_outcome"] for r in group)
                delta = sum(r[p + "_delta_us"] for r in group)
                ratio = geometric_mean(1/r[p + "_speedup"] for r in group) if group else None
                cells.extend([f"{1-ratio:+.2%}" if group else "—", f"{delta:+.3f}" if group else "—",
                              " / ".join(str(counts[k]) for k in ("胜", "负", "同选", "未定"))])
            lines.append("| " + " | ".join(cells) + " |")
        both = [r["label"] for r in ok["全部"]
                if r[f"direct_{pair}_outcome"] == r[f"confirm_{pair}_outcome"] == "胜"]
        lines += ["", f"两轮均六对全胜共 {len(both)} 例" + ("，包括" + "、".join(both) if both else "") + "。"]

    lines += ["", "## 逐例选型", "",
              "直测列按首测、复测列出双方中位耗时（µs）。base 表示退回起点。", "",
              "| 用例 | A | B | D | P | D 准入胜对数 | B → D | A → D |", "|---|---|---|---|---|---:|---:|---:|"]
    for row in rows:
        if row["status"] == "failed":
            lines.append(f"| {row['label']} | — | — | — | — | — | 失败 | 失败 |")
            continue
        cells = [row["label"], *(row[arm + "_selected"] for arm in "ABDP")]
        cells.append(f"{row['guard_wins']}/6" if "guard_wins" in row else "同选")
        for pair in ("BD", "AD"):
            results = []
            for phase in ("direct", "confirm"):
                p = phase + "_" + pair
                if row[p + "_outcome"] == "同选":
                    results = ["同选"]
                    break
                results.append(f"{row[p+'_left_us']:.3f} → {row[p+'_right_us']:.3f}（{row[p+'_outcome']}）")
            cells.append("<br>".join(results))
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## MinP 与框架对照", "",
              "| 形状 | 组别 | 实现 | 框架 µs | 所选 µs | 加速比 | 胜对数 |", "|---|---|---|---:|---:|---:|---:|"]
    for row in ok["MinP"]:
        choices = {}
        for arm in "ABDP":
            choices.setdefault(row[arm + "_selected"], []).append(arm)
        for key, arms in choices.items():
            p = arms[0] + "_ref"
            lines.append(f"| {row['shape']} | {' / '.join(arms)} | {key} | {row[p+'_left_us']:.3f} | "
                         f"{row[p+'_right_us']:.3f} | {row[p+'_speedup']:.4f}× | {row[p+'_wins']}/6 |")
    errors = [r for r in rows if r["status"] == "failed" or r["errors"] != "{}"]
    if errors:
        lines += ["", "## 失败与拒绝记录", "", *(f"- {r['label']}　{r['error']} {r['errors']}" for r in errors)]
    lines += ["", *history, "", "[逐例数据](cases.csv) · [原始回执](result.json) · "
              "[实验方法及局限](../../../../scripts/verification/study/db/README.md)", "",
              "CSV 中 direct 为首测，confirm 为复测。BD 表示左侧 B、右侧 D，其他键同理。"
              "speedup 为左侧耗时除以右侧耗时，wins 为右侧胜对数，delta_us 为右侧耗时减左侧耗时。"
              "D_vs_B 只有两轮都严格全胜或全负才记 repeat_win 或 repeat_loss，同选记 same，其余记 unresolved。"
              "这些记录仅供后续复验，不自动发布到经验库。本轮 910B2C 结果不计入 950PR 验收。", "",
              f"测试包 SHA-256 `{data['package']}`"]
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (outdir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    generate(json.loads(args.result.read_bytes()), args.outdir)

"""离线追溯 950PR 历史台账的空耗时，不覆盖原始测量或验收结论。"""
import argparse
import csv
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/verification/910b2c-study"
LEDGER = ROOT / "scripts/verification/ledger/data"
ASCEND = "TileOPs-ascend950"
GPU = "TileOPs"


def read(path):
    return json.loads(path.read_text("utf-8"))


def gaps():
    data = read(LEDGER / "base.json")
    for file in ("extra-team.json", "extra-cases.json"):
        data["byOp"].update(read(LEDGER / file))
    missing = {}
    for op, group in data["byOp"].items():
        names = [c["name"] for c in group["cases"] if c["us"] is None]
        if names:
            missing[op] = names
    return data["commit"], missing


def manifest(tree, missing):
    """两份 tileops 同名。各在独立进程内用自己的实例化程序生成 ID，不分配设备张量。"""
    sys.path.insert(0, str(ROOT / tree / "src"))
    from tileops.manifest import load_adts
    if tree == ASCEND:
        from tileops.manifest.workload import entry_plan, instantiate
    else:
        from tileops.manifest._workload import entry_plan, instantiate

    result = {}
    for file in sorted((ROOT / tree / "src/tileops/manifest/spec").glob("*.yaml")):
        source = file.read_text("utf-8")
        ops = [op for op in missing if f"\n{op}:" in "\n" + source]
        if not ops:
            continue
        entries = yaml.safe_load(source)
        for op in ops:
            plan = entry_plan(op, entries[op], load_adts(), resolve=False)
            cases = {}
            for row in entries[op]["workloads"]:
                label = row["label"]
                if not any(name == label or name.startswith(label + "-") for name in missing[op]):
                    continue
                for dtype in row.get("dtype_cases", [{}]):
                    call = instantiate(plan, row, dtype)
                    # 旧台账的规格候选仅含 label 与 dtype_cases，可能遗漏输出类型参数。
                    short = "-".join([label, *dtype.values()])
                    key = call.case_id if call.case_id in missing[op] else short
                    if key not in missing[op]:
                        continue
                    if key in cases:
                        raise ValueError(f"{op}/{key} 对应多个规格，须人工核对")
                    cases[key] = [call.case_id, call.params, call.tensors]
            result[op] = [file.relative_to(ROOT).as_posix(), cases]
    return result


def observations(op, names):
    """只按同算子和精确用例名引用交付记录。证据变化时要求重新核对。"""
    folder = ROOT / "operators" / op / "perf"
    file = folder / ("per_case.json" if (folder / "per_case.json").exists() else "perf.json")
    perf = read(file)
    refs = file.relative_to(ROOT).as_posix()
    if "cases" not in perf:
        records = (folder / "perf_records.jsonl").read_text("utf-8").splitlines()
        if perf["case"] or any(json.loads(r).get("case") for r in records):
            raise ValueError(f"{op} 已有带用例名的记录，须重新核对")
        for name in names:
            yield name, "规格候选", "", "", refs, "汇总耗时无用例 ID", "核对验收版本，提取逐例原始记录或重测"
        return

    source = "cases_refused" if "cases_refused" in perf else "cases"
    rows = {r["case"]: (i, r) for i, r in enumerate(perf[source])}
    for name in names:
        index, row = rows[name]
        path = f"{refs}#/{source}/{index}"
        if source == "cases_refused":
            feature = "softcap" if "softcap" in row["reason"] else "FP8 分页缓存"
            yield name, "内核拒绝", "", "", path, row["reason"], f"补齐 {feature} 支持，先对照精度再计时"
        elif "回退" in row.get("note", ""):
            yield name, "参考回退", row["t_us"], row["cont_us"], path, row["note"], "验证 complex128 实现和加载路径后重测"
        elif row.get("verified") is False:
            yield name, "未验证", row["t_us"], row["cont_us"], path, "verified=false，float64 参考受限", "在 CPU 或 GPU 计算同输入参考，核对输出与状态后重测"
        else:
            raise ValueError(f"{op}/{name} 发现待核对的计时证据")


def audit():
    commit, missing = gaps()
    ascend, gpu = [
        json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--manifest", tree]))
        for tree in (ASCEND, GPU)
    ]
    rows = []
    for op, names in missing.items():
        src, calls = ascend[op]
        gpu_src, other = gpu[op]
        for case, state, event, cont, path, reason, action in observations(op, names):
            canonical, params, tensors = calls[case]
            changes = []
            if case not in other or other[case][0] != canonical:
                check = "无同名项"
            else:
                for field, a, b in (("参数", params, other[case][1]), ("张量", tensors, other[case][2])):
                    changes.extend(f"{field}.{k}" for k in sorted(a.keys() | b.keys())
                                   if k not in a or k not in b or a[k] != b[k])
                check = "字段有差异" if changes else "字段相同"
            rows.append(dict(op=op, ledger_case=case, manifest_case=canonical, status=state,
                             observed_event_us=event, observed_cont_us=cont, source=path,
                             reason=reason, next_step=action, gpu_spec=check, differences=" ".join(changes),
                             ascend_source=src, gpu_source=gpu_src))
    return commit, rows


def zero_cases():
    kda = ROOT / "operators/KDAFwdOp"
    moe = ROOT / "operators/FusedMoESharedExpertFwdOp"
    test = read(kda / "tests/result.json")
    precision = read(moe / "precision/result.json")
    records = [json.loads(r) for r in (moe / "perf/perf_records.jsonl").read_text("utf-8").splitlines()]
    opt = read(moe / "perf/perf.json")["optimization"]
    ratio = opt["baseline_total_us"] / opt["final_total_us"]
    lines = []
    for folder in (kda, moe):
        op = folder.name
        corr = yaml.safe_load((folder / "MANIFEST.yaml").read_text("utf-8"))["correctness"]
        if corr["cases"] != 0:
            raise ValueError(f"{op} 正确性记录已更新，请重新核对")
        base = f"../../../operators/{op}"
        lines.append(f"- [{op}]({base}/MANIFEST.yaml) 的正确性清单为 `pass={str(corr['pass']).lower()}`、"
                     "`cases=0`。")
        if folder == kda:
            lines.append(f"  迁移时的[测试记录]({base}/tests/result.json) 为 `{test['status']}`，"
                         f"[精度记录]({base}/precision/result.json) 为 `{read(kda / 'precision/result.json')['status']}`。"
                         f"旧仓 `{test['historical_source_commit'][:12]}` 的 82/82 不能转入。"
                         f"按[测试说明]({base}/tests/README.md)重新验证输出和 FP32 末状态。")
        else:
            lines.append(f"  清单详情提到迁移前 13 例失败、1 例通过。[测试说明]({base}/tests/README.md) 标明拷入后未执行。"
                         f"[性能日志]({base}/perf/perf_records.jsonl) 中有 "
                         f"{len({r['workload_id'] for r in records if r['l0_pass']})} 个用例标记 `l0_pass=true`，"
                         f"[精度记录]({base}/precision/result.json) 仅覆盖 `{precision['case']}` 的 "
                         f"{len(precision['runs'])} 次取数。暂不确认正确性通过。"
                         f"按[交付仓测试](../../../TileOPs-ascend950/tests/ops/test_fused_moe_shared_expert.py)补齐共享和路由输出的逐例结果。")
            lines.append(f"  另据[性能汇总]({base}/perf/perf.json)，两版总耗时 {opt['baseline_total_us']:g} 和 "
                         f"{opt['final_total_us']:g} µs 的比值约为 {ratio:.3f} 倍。原文 `1695.157×` 与结构化字段冲突。")
    return lines


def render(commit, rows):
    counts = Counter(r["status"] for r in rows)
    gpu = Counter(r["gpu_spec"] for r in rows)
    ids = Counter(r["op"] for r in rows if r["manifest_case"] != r["ledger_case"])
    softcap = sum("softcap" in r["reason"] for r in rows)
    fp8 = sum("FP8 pages" in r["reason"] for r in rows)
    unmatched = "、".join(f"`{r['op']}/{r['manifest_case']}`" for r in rows if r["gpu_spec"] == "无同名项")
    lines = [
        "# 950PR 历史证据核对", "",
        f"[台账快照](../../../scripts/verification/ledger/data/) 对应上游 `{commit[:12]}`。"
        f"[逐例核对表](history-audit.csv) 列出 {len(rows)} 条主计时空值。"
        "本次没有可直接回填的有效耗时。保留原始台账、验收结论与空值。", "",
        f"- {counts['规格候选']} 条由规格展开。交付包的 `perf.json` 和 `perf_records.jsonl` 没有用例 ID，"
        "不能将汇总耗时分摊到各行。需找回同版本逐例记录或重新测量。",
        f"- {counts['内核拒绝']} 条由 GQAPaged 拒绝，其中 softcap {softcap} 条、FP8 分页缓存 {fp8} 条。"
        "补齐对应路径后先核对精度再计时。",
        f"- {counts['参考回退']} 条 FFTC2C 走参考回退，{counts['未验证']} 条 GDN 的 float64 参考受限。"
        "CSV 的 observed 列单列原始 Event 和连续发射耗时，仅供定位。", "",
        "## 逐算子证据", "",
        "| 算子与计时来源 | 缺值 | 原因 | GPU 字段相同 | 字段有差异 | GPU 无同名项 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for op in sorted({r["op"] for r in rows}):
        group = [r for r in rows if r["op"] == op]
        c = Counter(r["gpu_spec"] for r in group)
        file = group[0]["source"].split("#")[0]
        lines.append(f"| [{op}](../../../{file}) | {len(group)} | {group[0]['status']} | "
                     f"{c['字段相同']} | {c['字段有差异']} | {c['无同名项']} |")
    lines += [
        "", "## 用例身份与复测准备", "",
        f"按仓库内 [昇腾](../../../TileOPs-ascend950/src/tileops/manifest/workload.py) 和 "
        "[GPU](../../../TileOPs/src/tileops/manifest/_workload.py) 的实例化程序分别展开规格。"
        f"GQAVarlen 有 {ids['GQAVarlenFwdOp']} 个 FP8 候选的台账名少了输出类型后缀 `-bfloat16`。"
        "CSV 保留旧名和完整 ID，复测使用 manifest_case。", "",
        f"同名且构造参数、张量名称、形状和类型一致的有 {gpu['字段相同']} 例。"
        f"另有 {gpu['字段有差异']} 例字段有差异，可能涉及重命名或默认值，按 differences 列核对。"
        f"GPU 无同名项 {gpu['无同名项']} 例（{unmatched}），须先确认参考版本。"
        "未比对实际输入内容、数值精度或性能。source 采用仓库相对路径，# 后为 JSON Pointer。", "",
        "## 正确性为零例的两份清单", "", *zero_cases(), "",
        "在仓库根目录运行 `python scripts/verification/study/audit_history.py --check` 复核两份文件。"
        "去掉 `--check` 重新生成。仅依赖 Python 和 PyYAML，无需设备。", "",
    ]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {"history-audit.md": "\n".join(lines), "history-audit.csv": out.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--manifest", choices=(ASCEND, GPU), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps(manifest(args.manifest, gaps()[1])))
        sys.exit()
    for name, text in render(*audit()).items():
        path = REPORT / name
        if args.check:
            if path.read_text("utf-8") != text:
                raise SystemExit(f"{name} 已过期")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))

"""离线生成 910B2C 预验与 950PR 复验清单。只读交付源码，不加载历史内核。"""
import argparse
import ast
import csv
import io
import json
import re
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from study import control

ROOT = HERE.parents[2]
REPORT = ROOT / "reports/verification/910b2c-study/migration.md"
LEDGER = HERE.parent / "ledger/data"
LABELS = {"direct": "直接达标", "exempt": "豁免", "failed": "未达标"}

# 名称模式仅用于归类建议，不参与证据提取或判定。特殊分支放在通用分支前。
CHECKS = [
    ("^Add", "等形分块和通道广播分开测", "按广播路径核对分块、尾行与同步"),
    ("^Amax", "单轴和多轴归约对照", "查归约精度及跨块合并"),
    ("^RMSNorm", "核对权重、ε 和长行分段", "复核归约与融合路径的精度和访存"),
    ("^MinP", "比较 masked_fill 与 where，查端点", "核对阈值、并列最大值与保留位"),
    ("^TopP", "全词表排序，对照并列概率", "逐位复核概率边界及多遍扫描开销"),
    ("Sampling|FromProbs", "固定随机源，核对分布和边界", "复查采样分布、吞吐与偏差"),
    ("TopK", "核对并列值、索引与截断边界", "复核实际选择路径、排序与尾块"),
    ("FP8", "建立高精度参考，核对缩放与布局", "核实低精度指令路径、溢出与误差"),
    ("CacheWrite|CacheGather", "逐槽比对页表、索引及写回位置", "核对跨页边界与实际搬运量"),
    ("MergeAttention", "核对分片合并和极值稳定性", "复验归一化精度与分片合并耗时"),
    ("RoPE", "对照位置索引与旋转维度", "核实旋转布局、步长和融合路径"),
    ("Paged|WithKVCache", "核对页表和非整页序列", "复验跨页读取、长上下文与回退"),
    ("Bwd", "用小形状对照各输入梯度", "逐项验证反向累加精度与工作区"),
    ("Varlen", "对照变长偏移和分段掩码", "核查跨段隔离、短尾及负载分配"),
    ("^(DSA|GQA|MHA|MLA|NSA)", "核对头映射及注意力参考", "复核掩码、长序列误差与实际内核"),
    ("Permute", "核对路由索引、填充与还原", "检查空专家、偏斜分布和读写边界"),
    ("MoE|Expert", "按专家分解，核对路由与权重", "复验分组计算、负载偏斜与临时缓冲"),
    ("Gemm", "对照矩阵乘法及非整块输入", "复核分块、累加精度与搬运重叠"),
    ("Conv", "对照卷积边界与通道布局", "复测步长、填充和通道尾块"),
    ("SSD|Mamba|Scan|DeltaNet|GDN|GLA|KDA", "对照分块与顺序递推的状态", "复核长序列状态传递和累积误差"),
    ("MHC", "按阶段核对混合权重与结果", "检查归约精度与中间张量流量"),
    ("Hadamard|FFT", "按尺寸和类型核对变换参考", "复验分级变换、误差与回退"),
    ("Engram", "核对索引、批次和解码输出", "检查解码数据布局及边界读写"),
]


def evidence(folder):
    """每个标记给出一个直接出现的位置。优先引用非 baseline 文件。"""
    hits = {}
    files = sorted(folder.rglob("*.py"), key=lambda p: (p.stem.startswith("baseline"), p.as_posix()))
    for path in files:
        src = path.read_text("utf-8-sig")
        for node in ast.walk(ast.parse(src, filename=str(path))):
            label = None
            if isinstance(node, ast.keyword) and node.arg == "target" and isinstance(node.value, ast.Constant):
                if node.value.value in ("ascend", "npuir", "pto"):
                    label = node.value.value
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("SimdVF", "gemm", "Cube"):
                    label = node.func.attr
            elif isinstance(node, ast.Import) and any(i.name == "torch_npu" for i in node.names):
                label = "torch_npu"
            elif isinstance(node, ast.ImportFrom) and node.module == "torch_npu":
                label = "torch_npu"
            if label:
                hits.setdefault(label, (path, node.lineno))
        for match in re.finditer(r"\bnpuir\b", src, re.I):
            hits.setdefault("npuir 文本", (path, src.count("\n", 0, match.start()) + 1))
    if not hits:
        raise ValueError(f"没有可引用的源码位置 {folder}")
    return hits


def engram_aliases(data):
    """A benchmark directory can contain records for all three Engram operators."""
    folder = ROOT / "tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops"
    records, canonical = [], {}
    for stamp, op in (("20261203_101746_464199", "EngramGateConvBwdOp"),
                      ("20261203_101050_000063", "EngramGateConvFwdOp"),
                      ("20261125_005026_893589", "EngramDecodeFwdOp")):
        raw = json.loads((folder / f"{stamp}_{op}" / "benchmark.json").read_bytes())
        for row, case in zip(raw["records"], data["byOp"][op]["cases"], strict=True):
            if round(row["result"]["msprof"]["t_op_us"], 6) != case["us"]:
                raise ValueError(f"Engram 历史记录顺序不符 {op} {case['name']}")
            if row["operator"] == op:
                canonical[row["case_id"]] = (op, case["name"], row["params"])
            else:
                records.append((op, case["name"], row))
    aliases = {}
    for op, name, row in records:
        owner, label, params = canonical[row["case_id"]]
        if owner != row["operator"] or params != row["params"]:
            raise ValueError(f"Engram 原始算子或参数不符 {op} {name}")
        aliases.setdefault(op, {})[name] = dict(op=owner, case=label, id=row["case_id"])
    return aliases


def case_matrix(data, aliases):
    """按公开批次的完成顺序去重，只用 950PR 历史值计算差距。"""
    folder = REPORT.parent
    latest = {}
    reference = json.loads((LEDGER / "reference.json").read_text("utf-8"))
    index = json.loads((LEDGER / "diagnostics.json").read_bytes())
    diagnostics = {(op, case): record for op, items in index.items() for case, record in items.items()}
    for batch in ("first", "recheck", "sweep", "native", "hybrid", "portability", "attention",
                  "transfer", "cross-checks", "extended-study", "long-attention", "large-workloads",
                  "packed-gradients", "expert-weights", "packed-storage", "double-fft", "oracle-replay",
                  "expert-recheck", "repeat-audit"):
        with (folder / batch / "cases.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                latest[row["op"], row["case"]] = batch, row
    with (folder / "history-audit.csv").open(encoding="utf-8") as f:
        gaps = {(r["op"], r["ledger_case"]): r for r in csv.DictReader(f)}
    # 以下三项还有主计时存在、但没有可对照 MFU 的行。
    for name in ("MoEPermuteAlignFwdOp", "MoEPrePermuteFwdOp", "PagedKVCacheWriteFwdOp"):
        path = ROOT / data["byOp"][name]["path"].replace("03-算子交付/", "operators/")
        source = json.loads(path.read_text("utf-8-sig"))
        rows = source["cases"] if isinstance(source, dict) else source
        for row in rows:
            if name == "MoEPermuteAlignFwdOp":
                case = row["label"] + "-" + row["params"]["dtype"]
            else:
                case = row.get("label", row.get("case"))
            if row.get("metric") == "MFU":
                continue
            reason = ("原记录 FLOPs 为零，台账未计 MFU" if row.get("flops") == 0
                      else "原记录按延迟判定" if row.get("metric") == "latency" else "原记录未报 MFU")
            gaps[name, case] = dict(reason=reason, next_step="确认数据搬运或延迟型用例的验收指标")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["算子", "用例", "历史950主计时_us", "历史950_MFU_pct", "历史950_MBU_pct", "清单目标_pct",
                     "MFU差值_百分点", "历史MFU判定", "历史缺值原因", "建议补证", "910最近批次",
                     "910复验状态", "910试验类型", "910对照基线", "910候选", "910保留方案", "910决策", "910提交",
                     "910单次参考对拍", "重复记录实际算子", "重复记录对应用例", "重复记录原始ID",
                     "独立诊断类别", "独立诊断状态", "独立诊断匹配数", "独立诊断总数"])
    for op in data["ops"]:
        name, target = op["op"], op["target"]
        for c in data["byOp"][name]["cases"]:
            key = name, c["name"]
            alias = aliases.get(name, {}).get(c["name"], {})
            diagnostic = None if alias else diagnostics.pop(key, None)
            batch, study = latest.pop(key, ("", {}))
            gap = gaps.pop(key, {})
            mfu = c["mfu"]
            diff = "" if mfu is None else round(mfu - target, 8)
            verdict = "缺值" if mfu is None else "过线" if mfu > target else "未过线"
            writer.writerow([*key, c["us"], mfu, c["mbu"], target, diff, verdict, gap.get("reason"), gap.get("next_step"),
                             batch, "重复记录" if alias else study.get("status", "未测"), *(study.get(k) for k in
                             ("backend", "baseline", "candidate", "selected", "decision", "head")),
                             reference.get(name, {}).get(c["name"], ""),
                             alias.get("op"), alias.get("case"), alias.get("id"),
                             *(diagnostic[k] if diagnostic is not None else None
                               for k in ("kind", "status", "matched", "total"))])
    if latest or gaps:
        raise ValueError("复验或缺值证据未匹配台账用例")
    if diagnostics:
        raise ValueError(f"独立诊断未匹配实际归属用例 {sorted(diagnostics)}")
    return out.getvalue()


def render():
    data = json.loads((LEDGER / "base.json").read_text("utf-8"))
    for name in ("extra-team", "extra-cases"):
        data["byOp"].update(json.loads((LEDGER / f"{name}.json").read_text("utf-8")))
    ops = data["ops"]
    if {x["op"] for x in ops} != {f.parent.name for f in (ROOT / "operators").glob("*/MANIFEST.yaml")}:
        raise ValueError("交付包与台账不匹配，请先核对快照")
    aliases = engram_aliases(data)
    originals = {op: {c["name"] for c in group["cases"]} - aliases.get(op, {}).keys()
                 for op, group in data["byOp"].items()}
    distinct = sum(map(len, originals.values()))
    duplicates = sum(map(len, aliases.values()))
    modules = control.PROFILE | control.EXTRA
    definitions = 0
    studies = {}
    cases = {}
    for name in modules:
        mod = import_module("study." + name)
        op = mod.OP
        if extra := mod.CASES.keys() - originals.get(op, set()):
            raise ValueError(f"{name} 含清单外或重复归属用例 {op} {sorted(extra)}")
        definitions += len(mod.CASES)
        studies.setdefault(op, []).append(f"[{name} · {len(mod.CASES)}](../../../scripts/verification/study/{name}.py)")
        cases.setdefault(op, {}).update(mod.CASES)
    missing = {op: expected - cases.get(op, {}).keys() for op, expected in originals.items()}
    backends = Counter(x["backend"] for group in cases.values() for x in group.values())
    groups = {"已有预验脚本": [], "需补齐历史逐例耗时": [], "其他交付包": []}
    tags = Counter()
    totals = Counter()
    for x in ops:
        op = x["op"]
        group = data["byOp"][op]
        known = sum(c["us"] is not None for c in group["cases"])
        count = len(group["cases"])
        totals.update({"us": known, "cases": count, x["sourceVerdict"]: 1})
        source = group["path"].replace("03-算子交付/", "operators/")
        if not (ROOT / source).is_file():
            raise ValueError(source)
        hits = evidence(ROOT / "operators" / op / "kernel")
        tags.update(hits.keys())
        links = " · ".join(f"[{key}](../../../{path.relative_to(ROOT).as_posix()}#L{line})"
                           for key, (path, line) in sorted(hits.items()))
        before, after = next((a, b) for pat, a, b in CHECKS if re.search(pat, op))
        if op in studies:
            bucket = "已有预验脚本"
            before = " · ".join([*studies[op], before])
        elif known < count:
            bucket = "需补齐历史逐例耗时"
            before = ("先确认规格与实测范围" if not known else f"追查 {count-known} 例缺值") + "，" + before
        else:
            bucket = "其他交付包"
        if missing[op]:
            before += " · 暂无脚本 " + "、".join(sorted(missing[op]))
        groups[bucket].append(
            f"| {x['id']} | [{op}](../../../operators/{op}/MANIFEST.yaml) | {LABELS[x['sourceVerdict']]} "
            f"| [{known}/{count}](../../../{source}) | {links} | {before} | {after} |")
    if distinct + duplicates != totals["cases"]:
        raise ValueError("台账用例行数与实际归属不符")
    lines = [
        "# 从 910B2C 预验到 950PR 复验", "",
        "[逐例对照表](cases.csv) · MFU 差值为历史 950PR 数值减目标值，单位为百分点，严格大于零才过线。"
        "按算子和用例名关联最近的 910 选型回执。「重复记录」需查看实际归属行，其余缺少回执时标为「未测」。"
        "该状态只描述双候选选型，不能据此认定两台设备的工作负载等价。", "",
        f"[历史台账](../../../scripts/verification/ledger/data/) · 上游 `{data['commit'][:12]}` · "
        f"{len(ops)} 个算子，申报直接达标 {totals['direct']}、豁免 {totals['exempt']}、未达标 {totals['failed']}。"
        f"逐例表保留全部 {totals['cases']} 行，其中 {totals['us']} 行有历史主计时。"
        "分母含按规格展开的候选项，缺值不判失败。", "",
        f"Engram 的 {duplicates} 条记录在其他算子的报告中重复出现，按原始 ID、参数和计时核对"
        f"[实际归属](../../../scripts/verification/ledger/data/aliases.json)后，共有 {distinct} 个不同用例。"
        "重复行保留历史指标，脚本覆盖和 910 复验只按实际归属统计一次。", "",
        "最近批次为 `repeat-audit` 的行可查[前后两轮选型对照](repeat-audit/comparison.md)及"
        "[计时后第三种子核验](repeat-audit/cases.csv)。重复测量不增加独立用例数。", "",
        "第 23 至 26 列单列[独立诊断](../../../scripts/verification/ledger/data/diagnostics.json)的类别、"
        "状态、匹配数和总数。FLA 检查两个种子，FFT 检查两个种子下的两种实现。"
        "空白表示没有关联的诊断结果。独立诊断不计入选型、经验入库或 950PR 验收。", "",
        "## 已有证据", "",
        "- [910B2C 历史试点](../910b2c-pilot/README.md)两轮共覆盖 3 个不同用例。"
        "Add 为 FP32 等形预填充的 TileLang 分块，RMSNorm 为 BF16 单行解码，MinP 为 BF16 单行掩码。"
        "后两项是框架对照。此处不汇入后续实验或推断其他用例的结果。",
        f"- {len(modules)} 个登记模块共定义 {definitions} 条用例，按算子和用例名去重后，"
        f"脚本静态覆盖 {len(studies)} 个算子的 {sum(backends.values())}/{distinct} 个用例，"
        f"其中 TileLang {backends['tilelang']} 例、混合实现 {backends['hybrid']} 例、框架对照 {backends['torch']} 例。"
        "同一用例按最后登记的脚本归类一次。"
        f"逐模块核对后，所有脚本用例均有唯一归属，清单中缺少脚本的用例 {sum(map(len, missing.values()))} 个。"
        "实测状态以[各批次回执](README.md)为准。",
        f"- 仅扫描交付包 `kernel/**/*.py`。{tags['ascend']} 包出现 `target=\"ascend\"`，"
        f"{tags['SimdVF']} 包调用 `SimdVF`，{tags['gemm']} 包调用 `gemm`，"
        f"{tags['Cube']} 包调用 `Cube`，{tags['torch_npu']} 包导入 `torch_npu`。"
        f"显式 PTO 和 npuir 目标分别为 {tags['pto']}、{tags['npuir']} 包。"
        f"另有 {tags['npuir 文本']} 包提及 npuir，文字提及不计为编译目标。",
        "- 每个源码链接指向一个命中位置，可能属于备选实现或测试入口。"
        "静态出现不证明该路径已执行，未命中也不能排除间接依赖。", "",
        "## 复验顺序", "",
        "按行先固定输入、参考值和计时协议。在 910 上筛查语义或对照方案，"
        "再按[复现指南](../../../docs/reproduce.md)在 950PR 重新编译，核对实际加载路径及回退，"
        "逐例复核正确性、GPU 精度和性能。使用目标机峰值与实测时间重算指标，不能沿用 910 的收益。", "",
    ]
    for title, rows in groups.items():
        if not rows:
            continue
        lines.extend([f"### {title} · {len(rows)} 项", "",
                      "| 编号 | 算子 / 清单 | 原申报 | 耗时覆盖 | 950 交付源码线索 | 910 建议预验 | 950PR 追加核对 |",
                      "| ---: | --- | --- | ---: | --- | --- | --- |", *rows, ""])
    lines.extend(["在仓库根目录运行 `python scripts/verification/study/inventory.py` 更新本页。"
                  "加 `--check` 只检查内容是否一致。", ""])
    return {REPORT: "\n".join(lines), REPORT.with_name("cases.csv"): "\ufeff" + case_matrix(data, aliases),
            LEDGER / "aliases.json": json.dumps(aliases, sort_keys=True, indent=2) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, text in render().items():
        if args.check:
            if not path.is_file() or path.read_text("utf-8") != text:
                raise SystemExit(f"{path.name} 尚未更新")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))

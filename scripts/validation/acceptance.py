"""统一复测的空表和离线复算。只读数据，不能授予 S5 或豁免。"""
import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stages"))
from check import RULES, active_case_set, development_cases, number, record, require, seed_for

from precision_rules import PROTOCOL as VERSION, REGISTRY, kind_for, method_for
from tileops_precision import native_case_gap

TARGETS = json.loads((ROOT / "docs/acceptance/mfu_targets.json").read_bytes())
EVIDENCE = ("source_revision", "gpu_reference", "input_evidence", "precision_evidence",
            "cann", "torch_npu", "tilelang", "clock", "npu_smi", "peak_source")


def template(op):
    rule = RULES[op]
    case_set = active_case_set(op)
    return dict(protocol=VERSION, operator=op, case_set=case_set,
                metric=rule["metric"], target_pct=rule["target"],
                device="950PR/9579", exclusive=None, warmup=None, pytest_xml="pytest.xml",
                precision_policy="tileops", rule=REGISTRY["operators"][op],
                confirmed_manifest=None, peak_flops_s=None, peak_bytes_s=None,
                **dict.fromkeys(EVIDENCE, ""),
                cases={cid: dict(seed=seed_for(op, cid, case_set), params=c["params"], outputs=c["outputs"],
                                 comparator=kind_for(op, c["params"]), method=method_for(op, c["params"]),
                                 precision_runs=[], samples_ms=[], flops=c["flops"], read_write_bytes=None,
                                 **({} if c["flops"] else {"flops_evidence": ""}),
                                 bytes_source="", bytes_evidence="")
                       for cid, c in development_cases(op, case_set).items()})


def review(op, data, manifest, xml):
    rule = RULES[op]
    metric, target = rule["metric"], rule["target"]
    require(data["protocol"] == VERSION and data["operator"] == op and
            data["metric"] == metric and data["target_pct"] == target, "协议、算子或主指标与清单不符")
    case_set = active_case_set(op)
    require(data.get("case_set") == case_set, f"复测用例版本需为 {case_set or '默认团队用例'}")
    require(data["device"] == "950PR/9579" and data["exclusive"] is True and
            type(data["warmup"]) is int and data["warmup"] > 0, "需要 950PR/9579 独占与预热记录")
    for field in EVIDENCE:
        require(isinstance(data[field], str) and data[field].strip(), f"待补证据 {field}")
    for field in ("peak_flops_s", "peak_bytes_s"):
        require(number(data[field]) and data[field] > 0, f"待核对站点峰值 {field}")
    tests = xml.findall(".//testcase")
    require(tests and xml.find(".//skipped") is None and
            xml.find(".//failure") is None and xml.find(".//error") is None, "pytest 缺用例、跳过或失败")
    require(data["confirmed_manifest"] is True and isinstance(manifest, dict) and manifest.get("op") == op and
            TARGETS.get(manifest.get("category")) == target, "请确认本轮 MANIFEST、分类与精度规则")
    spec = REGISTRY["operators"][op]
    require(data["rule"] == spec and data["precision_policy"] == "tileops"
            and (manifest.get("precision") or {}).get("metric") == "tileops",
            "请确认本轮清单 precision.metric 为 tileops 并使用当前复测模板，不能套用旧标量阈值")
    cases = development_cases(op, case_set)
    require(isinstance(data["cases"], dict) and data["cases"].keys() == cases.keys(), "请覆盖全部团队 case_id")
    if spec["kind"] == "partial":
        missing = list(next(iter(cases.values()))["outputs"])[1:]
        raise ValueError(f"{op} 原生对照仅覆盖第一项，待补输出 {', '.join(missing)}")
    results = {}
    for cid, case in cases.items():
        if gap := native_case_gap(op, cid, case):
            raise ValueError(gap)
        row = data["cases"][cid]
        require(row["params"] == case["params"] and row["seed"] == seed_for(op, cid, case_set),
                f"{cid} 输入、类型或种子不符")
        kind = kind_for(op, case["params"])
        method = method_for(op, case["params"])
        require(row["comparator"] == kind and row["method"] == method and row["outputs"] == case["outputs"],
                f"{cid} 规则或输出清单不符")
        runs = row["precision_runs"]
        require(isinstance(runs, list) and len(runs) == 3, f"{cid} 需要三轮 TileOPs 原生比较记录")
        for i, run in enumerate(runs, 1):
            require(run.get("case_set") == case_set, f"{cid} 第 {i} 轮比较记录用例版本不符")
            require(run["case_id"] == cid and run["repeat"] == i and run["seed"] == row["seed"]
                    and run["method"] == method and run["kind"] == kind,
                    f"{cid} 第 {i} 轮用例、轮次、输入种子或原生比较器不符")
            require(re.fullmatch("[0-9a-f]{64}", run["gpu_sha256"]) and run["gpu_sha256"] == runs[0]["gpu_sha256"],
                    f"{cid} 三轮需复用同一 GPU 输入与参考输出包")
            if spec.get("probe"):
                require(run.get("probe_passed") is True, f"{cid} 第 {i} 轮缺原生分布检查")
            require(run["passed"] is True and run["checked_outputs"] == run["total_outputs"] == len(case["outputs"])
                    and not run.get("unchecked_reason") and number(run["max_abs_err"]) and run["max_abs_err"] >= 0,
                    f"{cid} 第 {i} 轮未通过全部输出的原生比较")
        times = row["samples_ms"]
        require(isinstance(times, list) and len(times) >= 3 and all(number(t) and t > 0 for t in times),
                f"{cid} 性能至少三次，填写每次设备净耗时（ms）")
        size, flops = row["read_write_bytes"], row["flops"]
        require(number(size) and size > 0 and row["bytes_source"] in {"msprof", "estimated"}
                and isinstance(row["bytes_evidence"], str) and row["bytes_evidence"].strip(),
                f"{cid} 需写明实测读写字节或按实际访问次数估算的依据")
        require(number(flops) and flops == case["flops"], f"{cid} 算量与冻结清单不符")
        if flops == 0:
            require(metric == "MBU" and str(row.get("flops_evidence") or "").strip(),
                    f"{cid} 请在 flops_evidence 中核实纯搬运零算量，缺失算量应提交维护者核定")
        ms = median(times)
        results[cid] = dict(comparator=kind, passed_rounds=3, max_abs_err=max(r["max_abs_err"] for r in runs),
                            median_ms=ms, min_ms=min(times), max_ms=max(times),
                            MFU=flops * 1e5 / (ms * data["peak_flops_s"]),
                            MBU=size * 1e5 / (ms * data["peak_bytes_s"]))
    score = mean(row[metric] for row in results.values())
    state = "高于目标，待人工核验" if score > target else (
        "恰好压线，比较符待确认" if score == target else "低于目标，未授予豁免")
    return dict(protocol=VERSION, operator=op, case_set=case_set, metric=metric, target_pct=target,
                average_pct=score, gap_pp=score-target, performance=state, cases=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operator", choices=RULES, metavar="算子名")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit", action="store_true", help="检查当前团队用例、参数和 TileOPs 比较器来源")
    action.add_argument("--template", action="store_true")
    action.add_argument("--evidence", type=Path, help="当前复测表路径")
    p.add_argument("--manifest", type=Path, help="本轮已确认的 MANIFEST.yaml")
    p.add_argument("--output", type=Path, help="写入新文件，默认输出到终端")
    args = p.parse_args()
    op = args.operator
    if args.audit:
        from tileops_precision import audit
        try:
            result = audit(op)
        except (ImportError, ValueError) as err:
            p.error(f"来源核对未完成，检查 docs/acceptance/tileops.md 的版本与依赖。{err}")
    elif args.template:
        result = template(op)
    else:
        if not args.manifest:
            p.error("请用 --manifest 提供本轮已确认的 MANIFEST.yaml，不能默认沿用旧申报")
        import yaml
        try:
            data = record(args.evidence.read_bytes(), str(args.evidence))
            manifest = yaml.safe_load(args.manifest.read_text("utf8"))
            xml = ElementTree.parse(args.evidence.parent / data["pytest_xml"])
            result = review(op, data, manifest, xml)
        except (OSError, ValueError, TypeError, KeyError, ElementTree.ParseError, yaml.YAMLError) as err:
            p.error(f"复测未通过核对，{err}")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    main()

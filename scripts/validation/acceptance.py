"""统一复测的空表和离线复算。只读数据，不能授予 S5 或豁免。"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stages"))
from check import CASES, RULES, number, record, require, seed_for

VERSION = "2026-12-30"
TARGETS = json.loads((ROOT / "docs/acceptance/mfu_targets.json").read_bytes())
EVIDENCE = ("source_revision", "gpu_reference", "input_evidence", "precision_evidence",
            "cann", "torch_npu", "tilelang", "clock", "npu_smi", "peak_source")


def template(op):
    rule = RULES[op]
    return dict(protocol=VERSION, operator=op, metric=rule["metric"], target_pct=rule["target"],
                device="950PR/9579", exclusive=None, warmup=None, pytest_xml="pytest.xml",
                confirmed_manifest=None, peak_flops_s=None, peak_bytes_s=None,
                **dict.fromkeys(EVIDENCE, ""),
                cases={cid: dict(seed=seed_for(op, cid), params=c["params"], gpu_passed_outputs=[],
                                 precision_values=[], samples_ms=[], flops=c["flops"], read_write_bytes=None,
                                 **({} if c["flops"] else {"flops_evidence": ""}),
                                 bytes_source="", bytes_evidence="")
                       for cid, c in CASES[op].items()})


def review(op, data, manifest, xml):
    rule = RULES[op]
    metric, target = rule["metric"], rule["target"]
    require(data["protocol"] == VERSION and data["operator"] == op and
            data["metric"] == metric and data["target_pct"] == target, "协议、算子或主指标与清单不符")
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
            TARGETS.get(manifest.get("category")) == target, "请确认本轮 MANIFEST、分类与精度阈值")
    prec = manifest.get("precision") or {}
    mode, threshold = prec.get("metric"), prec.get("threshold")
    require(number(threshold) and ((mode == "rel_err" and threshold >= 0) or
            (mode == "cos_sim" and -1 <= threshold <= 1)), "精度指标或数值阈值待确认")
    cases = CASES[op]
    require(isinstance(data["cases"], dict) and data["cases"].keys() == cases.keys(), "请覆盖全部官方 case_id")
    results = {}
    for cid, case in cases.items():
        row = data["cases"][cid]
        require(row["params"] == case["params"] and row["seed"] == seed_for(op, cid),
                f"{cid} 输入、类型或种子不符")
        require(sorted(row["gpu_passed_outputs"]) == sorted(case["outputs"]), f"{cid} GPU 全输出对照未通过")
        values = row["precision_values"]
        require(isinstance(values, list) and len(values) == 3 and all(number(x) for x in values),
                f"{cid} 精度须保留三次结果")
        if mode == "rel_err":
            worst = max(values)
            require(min(values) >= 0 and worst <= threshold, f"{cid} 相对误差最差值 {worst} 不合格")
        else:
            worst = min(values)
            require(max(values) <= 1 and worst >= threshold, f"{cid} 余弦相似度最差值 {worst} 不合格")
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
        results[cid] = dict(worst=worst, median_ms=ms, min_ms=min(times), max_ms=max(times),
                            MFU=flops * 1e5 / (ms * data["peak_flops_s"]),
                            MBU=size * 1e5 / (ms * data["peak_bytes_s"]))
    score = mean(row[metric] for row in results.values())
    state = "高于目标，待人工核验" if score > target else (
        "恰好压线，比较符待确认" if score == target else "低于目标，未授予豁免")
    return dict(protocol=VERSION, operator=op, metric=metric, target_pct=target,
                average_pct=score, gap_pp=score-target, performance=state, cases=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operator", choices=RULES, metavar="算子名")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--template", action="store_true")
    action.add_argument("--evidence", type=Path, help="当前复测表路径")
    p.add_argument("--manifest", type=Path, help="本轮已确认的 MANIFEST.yaml")
    p.add_argument("--output", type=Path, help="写入新文件，默认输出到终端")
    args = p.parse_args()
    op = args.operator
    if args.template:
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
        except (OSError, ValueError, TypeError, ElementTree.ParseError, yaml.YAMLError) as err:
            p.error(f"复测未通过核对，{err}")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    main()

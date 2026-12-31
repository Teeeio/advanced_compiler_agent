"""Verify the pinned Round 11 RoPE development bundle without an NPU."""
import argparse
import ast
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
REV = "8b5d15d1b860275707e8057fb7b44260b959ea11"
EXAMPLE = "tilelang-mlir-ascend-950/examples/rope_perf11/perf_opt"
DELIVERY = "03-算子交付/RoPEFwdOp"
FILES = {
    "candidate/RoPEFwdOp.py": f"{EXAMPLE}/RoPEFwdOp.py",
    "experiments/bench_one.py": f"{EXAMPLE}/experiments/bench_one.py",
    "experiments/measure_all.py": f"{EXAMPLE}/experiments/measure_all.py",
    "evidence/2026-12-28.json": f"{DELIVERY}/perf/local_20261228/final_snapshot_5rep.json",
    "evidence/2026-12-29.json": f"{DELIVERY}/perf/local_20261229/final_snapshot_5rep.json",
}


def constant(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if name == "WORKLOADS":
                return {
                    ast.literal_eval(key): {arg.arg: ast.literal_eval(arg.value) for arg in case.keywords}
                    for key, case in zip(node.value.keys, node.value.values)
                }
            return ast.literal_eval(node.value)
    raise ValueError(f"原脚本缺少 {name}")


def prepare(source_repo=None):
    files = {}
    for target, source in FILES.items():
        if source_repo is None:
            files[target] = (HERE / target).read_bytes()
        else:
            files[target] = subprocess.check_output(["git", "-C", str(source_repo), "show", f"{REV}:{source}"])
    order = constant(files["experiments/measure_all.py"], "ORDER")
    peak = constant(files["experiments/measure_all.py"], "PEAK_HBM")
    shapes = constant(files["experiments/bench_one.py"], "WORKLOADS")
    if len(order) != 7 or set(order) != set(shapes):
        raise ValueError("旧脚本的用例范围发生变化")
    history = {}
    for target, data in files.items():
        if target.endswith(".py"):
            ast.parse(data, filename=target)
            continue
        report = json.loads(data)
        if [r["workload"] for r in report["cases"]] != order or report["n"] != len(order):
            raise ValueError(f"{target} 用例范围不一致")
        for row in report["cases"]:
            case = shapes[row["workload"]]
            query = math.prod(case["query_shape"])
            key = math.prod(case["key_shape"]) if case["key_shape"] else 0
            dtype_bytes = 4 if case["dtype"] == "float32" else 2
            position_bytes = 8 if case["position_dtype"] == "int64" else 4
            declared = 2 * dtype_bytes * (query + key) + position_bytes * math.prod(case["positions_shape"])
            samples = row["samples"]
            if len(samples) != 5 or median(samples) != row["latency_us"] or declared != row["declared_bytes"]:
                raise ValueError(f"{target} {row['workload']} 的样本或声明字节不一致")
            # The archived latency and MBU are rounded before export.
            mbu = 100 * declared / (median(samples) * 1e-6 * peak)
            if not math.isclose(mbu, row["mbu_pct"], rel_tol=0.0005):
                raise ValueError(f"{target} {row['workload']} 的 MBU 无法复算")
        average = round(mean(row["mbu_pct"] for row in report["cases"]), 3)
        count = sum(row["mbu_pct"] >= 90 for row in report["cases"])
        if average != report["mbu_pct_arithmetic_mean"] or count != report["met_90_count"]:
            raise ValueError(f"{target} 汇总不一致")
        history[target] = {"mean_mbu_pct": average, "cases_at_90": count, "evidence": "historical"}
    profile = {
        "operator": "RoPEFwdOp",
        "profile": "gpu-reference-workloads-round11",
        "scope": "development",
        "route": "AscendNPU-IR",
        "source": {"repo": "Teeeio/advanced_compiler_agent", "pr": 124, "revision": REV},
        "measurement": {
            "device": "Ascend950PR_9579", "historical_cann": "9.2.1", "tilelang": "0.1.15",
            "metric": "MBU", "target_pct": 90, "hbm_peak_bytes_s": int(peak),
            "samples_per_case": 5, "sample": "msopprof Task Duration",
            "case_reduce": "median", "total_reduce": "unweighted_mean",
        },
        "cases": [{"id": name, **shapes[name]} for name in order],
        "historical_reports": history,
        "files": {
            target: {"source_path": FILES[target], "sha256": hashlib.sha256(data).hexdigest()}
            for target, data in files.items()
        },
    }
    config = HERE / "profile.json"
    canonical = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
    if config.exists() and config.read_text(encoding="utf-8") != canonical:
        raise ValueError("文件摘要或逐例配置与 profile.json 不一致")
    if source_repo is not None:
        for target, data in files.items():
            path = HERE / target
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"{path} 已被修改，先保留该版本再提取固定基线")
        for target, data in files.items():
            path = HERE / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        config.write_text(canonical, encoding="utf-8", newline="\n")
    elif not config.exists():
        raise FileNotFoundError(config)
    for target, result in history.items():
        print(f"{target} · 7 例 × 5 次 · 等权平均 MBU {result['mean_mbu_pct']:.3f}% · 过线 {result['cases_at_90']}/7")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-git", type=Path, help="可选，从包含固定提交的 Git 仓库核对或补取原文件")
    prepare(parser.parse_args().from_git)

"""Index old development benchmark evidence and export reviewed test bundles."""
import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
from io import BytesIO
from pathlib import Path
from statistics import mean, median
from tarfile import open as open_tar
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/xiaolv-667/advanced_compiler_agent"
DELIVERY = "03-算子交付"
REFERENCE = "ef3b39fd2ecb132f1a3d0c3c29afb64248439135"
ROPE_REVISION = "7140715b152c6b15487b228c8cbc5f7314d53d07"
ROPE_TASK = "tilelang-mlir-ascend-950/examples/rope_perf11/perf_opt"
ROPE_REPORT = f"{DELIVERY}/RoPEFwdOp/perf/local_20261231/final_snapshot_5rep.json"
FROZEN = {"RoPEFwdOp": "rope-round11", "SSDChunkCumsumFwdOp": "ssd-cumsum-event-03"}
DATA_EXTENSIONS = {".json", ".jsonl", ".csv"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def blob(repo, revision, path):
    return git(repo, "show", f"{revision}:{path}")


def inventory(repo):
    operators = json.loads((HERE / "catalog.json").read_bytes())
    files = git(repo, "ls-tree", "-r", "--name-only", "-z", REFERENCE,
                "--", DELIVERY, "05-结果留痕").decode().split("\0")
    evidence = {op: [] for op in operators}
    runners = {op: [] for op in operators}
    for path in filter(None, files):
        parts = path.split("/")
        index = 1 if parts[0] == DELIVERY else 2
        if len(parts) <= index + 1:
            continue
        op = parts[index]
        if op not in operators:
            continue
        if Path(path).suffix in DATA_EXTENSIONS and (index == 2 or parts[2] in {"perf", "evidence"}):
            evidence[op].append(path)
        if parts[0] == DELIVERY and (parts[2:4] in (["perf", "run.py"], ["perf", "run.sh"])
                                      or parts[2:4] == ["tests", "benchmark"] and path.endswith(".py")):
            runners[op].append(path)
    rows = []
    for op in operators:
        rows.append(dict(operator=op, evidence_candidates=evidence[op], runner_candidates=runners[op],
                         frozen_suite=FROZEN.get(op)))
    return dict(repository=UPSTREAM, revision=REFERENCE, operators=rows)


def assignment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise ValueError(f"原始测试脚本缺少 {name}")


def write_bundle(output, profile, files, readme):
    entries = files | {"suite.json": json.dumps(profile, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       "README.md": readme}
    with ZipFile(output, "x") as bundle:
        for name, data in sorted(entries.items()):
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return profile


def pack_rope(repo, output):
    paths = {
        "candidate/RoPEFwdOp.py": f"{ROPE_TASK}/RoPEFwdOp.py",
        "experiments/bench_one.py": f"{ROPE_TASK}/experiments/bench_one.py",
        "experiments/measure_all.py": f"{ROPE_TASK}/experiments/measure_all.py",
        "evidence/final_snapshot_5rep.json": ROPE_REPORT,
    }
    files = {name: blob(repo, ROPE_REVISION, path) for name, path in paths.items()}
    bench, measure = files["experiments/bench_one.py"], files["experiments/measure_all.py"]
    table = assignment(bench, "WORKLOADS")
    workloads = {ast.literal_eval(key): {arg.arg: ast.literal_eval(arg.value) for arg in value.keywords}
                 for key, value in zip(table.keys, table.values, strict=True)}
    order = ast.literal_eval(assignment(measure, "ORDER"))
    peak = ast.literal_eval(assignment(measure, "PEAK_HBM"))
    report = json.loads(files["evidence/final_snapshot_5rep.json"])
    rows = report["cases"]
    if len(order) != 7 or set(order) != workloads.keys() or [row["workload"] for row in rows] != order:
        raise ValueError("原脚本的 7 个用例与逐例实测记录不一致")
    cases = []
    for row in rows:
        wid = row["workload"]
        case = workloads[wid]
        elements = math.prod(case["query_shape"]) + (math.prod(case["key_shape"]) if case["key_shape"] else 0)
        tensor_bytes = 4 if case["dtype"] == "float32" else 2
        position_bytes = 8 if case["position_dtype"] == "int64" else 4
        size = 2 * elements * tensor_bytes + math.prod(case["positions_shape"]) * position_bytes
        samples = row["samples"]
        if len(samples) != 5 or min(samples) <= 0 or median(samples) != row["latency_us"] or size != row["declared_bytes"]:
            raise ValueError(f"{wid} 的旧计时样本或字节数与测试定义不符")
        if not math.isclose(100 * size / (row["latency_us"] * 1e-6 * peak), row["mbu_pct"], rel_tol=0.0005):
            raise ValueError(f"{wid} 的历史 MBU 无法复算")
        cases.append(dict(case_id=wid, seed=0, params=case, declared_bytes=size))
    score = round(mean(row["mbu_pct"] for row in rows), 3)
    if report["n"] != len(cases) or report["mbu_pct_arithmetic_mean"] != score:
        raise ValueError("历史全量均值无法复算")
    profile = dict(operator="RoPEFwdOp", case_set="rope-round11", source=dict(repo=UPSTREAM, revision=ROPE_REVISION),
                   protocol=dict(metric="msopprof Task Duration(us)", repeats=5, case_reduce="median",
                                 total_reduce="equal_weight_mean", mbu_peak=peak),
                   historical_mbu_pct=score, cases=cases,
                   files={name: dict(path=path, sha256=hashlib.sha256(files[name]).hexdigest())
                          for name, path in paths.items()})
    return write_bundle(output, profile, files, """# RoPE 原交付 7 例开发测试包

`suite.json` 固定历史提交、实际执行的逐例参数、计时定义和归档指纹。随包的历史样本供对照。

在授权、健康且空闲的 Ascend950PR_9579 上，使用旧方案匹配的环境（记录为 CANN 9.2.1、TileLang 0.1.15）。将获准的设备设置为逻辑卡 0。解压后执行：

```sh
python candidate/RoPEFwdOp.py --level all
mkdir runs
python experiments/measure_all.py --module candidate/RoPEFwdOp.py --reps 5 \\
  --out-root runs/profile --tag round11-recheck --json runs/results.json
```

保留环境、正确性回执和 `runs/` 原始记录。新实现需要提供原测试入口使用的 Q/K、位置和频率表接口。任一用例失败就记录真实原因，完整均值按七例等权计算。
""")


def pack_cumsum(repo, output):
    op = "SSDChunkCumsumFwdOp"
    delivery = f"{DELIVERY}/{op}"
    raw_path = f"{delivery}/perf/raw_samples.json"
    summary_path = f"{delivery}/perf/result.json"
    paths = [f"{delivery}/{name}" for name in (
        "cumsum_delivery.py", "kernel", "perf/run.py", "perf/summarize.py", "evidence/official-h200.json",
        "perf/raw_samples.json", "perf/result.json",
    )]
    paths.extend(f"TileOPs-ascend950/{name}" for name in ("src", "benchmarks", "workloads"))
    archive = git(repo, "archive", "--format=tar", REFERENCE, "--", *paths)
    with open_tar(fileobj=BytesIO(archive)) as source:
        files = {item.name: source.extractfile(item).read() for item in source if item.isfile()}
    # Preserve the old sample bytes in the archive. Use the same JSON spelling
    # as cases.json for non-finite parameter bounds, such as dt_max.
    raw = json.loads(files[raw_path], parse_constant=str)
    summary = json.loads(files[summary_path])
    by_case = {row["case"]: row for row in summary["cases"]}
    if len(raw) != 5 or {row["case"] for row in raw} != by_case.keys():
        raise ValueError("SSDChunkCumsum 逐例原始记录与旧交付汇总不一致")
    cases = []
    for row in raw:
        case_id, size, peak = row["case"], row["bytes"], row["bandwidth_reference_bytes_s"]
        result = row["implementations"]["optimized"]
        timing = result["measurement"]
        samples = timing["samples_ms"]
        if (timing["timer"] != "torch.npu.Event" or len(samples) != 15 or min(samples) <= 0
                or median(samples) != timing["median_ms"] or size != by_case[case_id]["bytes"]):
            raise ValueError(f"{case_id} 的旧计时样本或字节数无法核对")
        if not math.isclose(size / (median(samples) * 1e-3 * peak), result["mbu"]):
            raise ValueError(f"{case_id} 的历史 MBU 无法复算")
        cases.append(dict(case_id=case_id, seed=row["seed"], params=row["params"], declared_bytes=size))
    score = round(100 * mean(row["implementations"]["optimized"]["mbu"] for row in raw), 3)
    hashes = {path: dict(path=path, sha256=hashlib.sha256(data).hexdigest()) for path, data in files.items()}
    profile = dict(operator=op, case_set=FROZEN[op], source=dict(repo=UPSTREAM, revision=REFERENCE),
                   protocol=dict(metric="torch.npu.Event full operator", repeats=15,
                                 case_reduce="median", total_reduce="equal_weight_mean"),
                   historical_mbu_pct=score, cases=cases, files=hashes)
    return write_bundle(output, profile, files, f"""# SSDChunkCumsum 原交付 5 例开发测试包

`suite.json` 固定旧交付实际运行的五个用例、种子和文件指纹。原始记录使用 NPU Event 测全算子耗时。

在已配置旧仓依赖的 950PR 环境中，将获准的健康空闲设备设为逻辑卡 0。从解压根目录执行：

```sh
python '{delivery}/perf/run.py' --verify-only --run-dir runs/verify
python '{delivery}/perf/run.py' --timer event --run-dir runs/event
```

保存正确性结果和逐次样本。每例使用旧协议中位数，五例等权汇总。其他计时协议分别保存。
""")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="旧仓本地 Git 工作副本")
    modes = cli.add_subparsers(dest="mode", required=True)
    modes.add_parser("inventory", help="输出 75 项旧交付证据和入口索引")
    pack = modes.add_parser("pack", help="从已核对的旧版提交导出完整测试包")
    pack.add_argument("operator", choices=FROZEN)
    pack.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.mode == "inventory":
        result = inventory(args.source)
    elif args.operator == "RoPEFwdOp":
        result = pack_rope(args.source, args.output)
    else:
        result = pack_cumsum(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

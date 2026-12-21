"""离线复核 MinP 历史配对测量，导出环境与逐例样本。无需加载 NPU 代码。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


OP = Path(__file__).resolve().parents[1] / "operators" / "MinPMaskFwdOp"
DEST = OP / "experiments" / "20261210-minp-replay"
PROTOCOL = "minp-site-paired-ffts-platform-clock-v1"
PEAK, BANDWIDTH = 23_654_400_000_000, 1_600_000_000_000


def replay():
    perf = OP / "perf"
    reference = json.loads((OP / "evidence/correctness.json").read_text(encoding="utf-8"))
    if (reference["cases"] != 29 or reference["passed"] != 29 or reference["failed"] or reference["skipped"]
            or len(reference["results"]) != 29 or any(r["status"] != "passed" for r in reference["results"])):
        raise ValueError("无法核实原报告的 29 项同设备参考测试")
    env = json.loads((perf / "environment.json").read_text(encoding="utf-8"))
    if (env["device"] != "Ascend950PR_9579" or env["physical_device"] != 3
            or env["clock_policy"] != "platform-default" or env["formal_locked_protocol"] is not False
            or env["reservation"]["allow_shared"] is not True):
        raise ValueError("设备、时钟或共享策略与历史协议不符")
    # 原始 source_sha256 字典按测量时的路径索引，保留旧键。
    for source in ("03-算子交付/MinPMaskFwdOp/kernel/baseline.py",
                   "TileOPs-ascend950/src/tileops/kernels/ascend/sampling/min_p.py"):
        snapshot = OP / "kernel" / Path(source).name
        content = snapshot.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != env["source_sha256"][source]:
            raise ValueError(f"{snapshot.name} 与测量环境中的 SHA256 不符")

    cann, packages = env["cann_components"], env["packages"]
    environment = {
        "device": env["device"], "cann": cann["CANN"], "driver": cann["DRIVER"],
        "torch": packages["torch"], "torch_npu": packages["torch-npu"], "tilelang": packages["tilelang"],
        "protocol": PROTOCOL,
        "timing": ("物理卡 3，同进程同输入，三轮顺序为基线先、候选先、基线先。"
                   "每轮每版预热 3 次、采样 5 次，每次调用前驱逐 1 GiB 缓存。"
                   "取 FFTS 设备执行区间并集，排除编译、预热、驱逐和主机间隙。"
                   "每例每版取 15 次中位数。平台默认时钟，允许共享。"),
        "clock_locked": False, "exclusive": False,
        "compute_peak_ops_s": PEAK, "bandwidth_bytes_s": BANDWIDTH,
        "flops_basis": "2×B×V + 2×B，按最大值归约和比较计等价操作，使用 FP32 Vector 参考峰值。",
        "bytes_basis": "2×B×V×元素字节数 + 4×B，按逻辑接口流量估算，未实测 HBM 流量。",
    }
    rows = json.loads((perf / "result.json").read_text(encoding="utf-8"))
    samples = [json.loads(line) for line in (perf / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 8 or len({row["case_id"] for row in rows}) != 8 or len(samples) != 240:
        raise ValueError("预期 8 个不同用例和 240 条样本")

    results = []
    stream = iter(samples)
    for row in rows:
        case, b, v, dtype = row["case_id"], row["batch"], row["vocab"], row["dtype"]
        size = {"float16": 2, "bfloat16": 2, "float32": 4}[dtype]
        seed = hashlib.sha256(f"MinPMaskFwdOp::{case}".encode()).digest()[:4]
        hashes = row["input_sha256"]
        if (row["seed"] != int.from_bytes(seed, "little") or len(hashes) != 2
                or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
                or row["flops"] != 2 * b * v + 2 * b or row["bytes"] != 2 * b * v * size + 4 * b
                or row["compute_peak_ops_s"] != PEAK or row["bandwidth_reference_bytes_s"] != BANDWIDTH):
            raise ValueError(f"{case} 输入标识或性能计算口径不符")

        # 按 perf/run.py 的实际交替顺序重建每版的记录，保留所有字段供逐值比对。
        records = {"baseline": [], "optimized": []}
        for rnd in range(3):
            for tag in (records if rnd % 2 == 0 else reversed(records)):
                for index in range(5):
                    sample = next(stream)
                    if (sample.pop("case_id") != case or sample.pop("implementation") != tag
                            or sample["round"] != rnd or sample["index"] != index
                            or sample["uncovered_named_tasks"] or sample["profile_excluded_kernel_count"]
                            or sample["named_kernel_count"] != (2 if tag == "baseline" else 1)
                            or not math.isfinite(sample["latency_ms"]) or sample["latency_ms"] <= 0):
                        raise ValueError(f"{case} {tag} 第 {rnd+1} 轮第 {index+1} 条样本异常")
                    records[tag].append(sample)

        result = {
            "case": case, "shape": [b, v], "dtype": dtype, "seed": row["seed"], "input_sha256": hashes,
            "flops": row["flops"], "io_bytes": row["bytes"],
        }
        medians = {}
        for tag, key in (("baseline", "baseline_us"), ("optimized", "candidate_us")):
            impl = row["implementations"][tag]
            if impl["correctness"] != {"checked_outputs": 1, "total_outputs": 1,
                                       "max_abs_err": 0.0, "unchecked_reason": None}:
                raise ValueError(f"{case} {tag} 正确性记录异常")
            times = [sample["latency_ms"] for sample in records[tag]]
            medians[tag] = statistics.median(times)
            if impl["measurement"] != {
                "protocol": PROTOCOL, "formal_locked_protocol": False, "warmup_per_round": 3,
                "rounds": 3, "samples_per_round": 5, "cache_eviction_bytes": 1 << 30,
                "samples_ms": times, "median_ms": medians[tag], "mean_ms": statistics.mean(times),
                "min_ms": min(times), "max_ms": max(times), "records": records[tag],
            }:
                raise ValueError(f"{case} {tag} 协议、原始样本或统计值不一致")
            seconds = medians[tag] / 1000
            if (impl["mfu"] != row["flops"] / (PEAK * seconds)
                    or impl["mbu"] != row["bytes"] / (BANDWIDTH * seconds)):
                raise ValueError(f"{case} {tag} MFU 或 MBU 复算不一致")
            result[key] = [round(ms * 1000, 3) for ms in times]
        if row["speedup"] != medians["baseline"] / medians["optimized"]:
            raise ValueError(f"{case} 加速比复算不一致")
        result.update(status="paired", reason="")
        results.append(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return {
        DEST / "environment.json": (json.dumps(environment, ensure_ascii=False, indent=2) + "\n").encode(),
        DEST / "results.jsonl": ("\n".join(results) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只读核对两个已生成文件，忽略系统换行差异")
    args = parser.parse_args()
    try:
        outputs = replay()
        missing = []
        for path, expected in outputs.items():
            if not path.exists() and not args.check:
                missing.append(path)
            elif path.read_bytes().replace(b"\r\n", b"\n") != expected:
                raise ValueError(f"{path.name} 内容不一致，拒绝覆盖")
        for path in missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(outputs[path])
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"MinPMaskFwdOp 历史复核通过，8 例、240 条样本，新增 {len(missing)} 个文件。")


if __name__ == "__main__":
    main()

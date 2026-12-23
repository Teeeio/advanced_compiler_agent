"""Capture a branch hypothesis before execution and compare against its paired measurement."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def positive(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def plan(data, source):
    for key in ("evidence", "bottleneck", "change", "falsifier", "revision"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"missing {key}")
    lo, hi = data["expected_us"]
    if not (positive(lo) and positive(hi) and lo <= hi and positive(data["base_us"])):
        raise ValueError("invalid time forecast")
    for name, (used, limit) in data["resources"].items():
        if not (positive(used) and positive(limit) and used <= limit):
            raise ValueError(f"invalid or over budget: {name}")
    if not data["resources"]:
        raise ValueError("missing resource estimate")
    return dict(data, sha256=hashlib.sha256(source).hexdigest())


def review(saved, result):
    if result["sha256"] != saved["sha256"]:
        raise ValueError("source changed after forecast")
    if result["status"] != "ok":
        return dict(outcome="invalid", error=result["error"], next_check="先解释失败，不能用失败样本推断速度")
    base, actual = result["base_us"], result["actual_us"]
    if not (positive(base) and positive(actual)):
        raise ValueError("invalid paired measurement")
    # Rebase for clock drift. Preserve the original absolute interval as well.
    low, high = (t / saved["base_us"] * base for t in saved["expected_us"])
    if actual > high:
        outcome, action = "slower", "核对瓶颈判断与新增开销，换方向或先验证遗漏成本"
    elif actual < low:
        outcome, action = "faster", "复测超预期收益，检查实际减少的操作与流量"
    else:
        outcome, action = "inside", "核对预期指标是否同向，再决定保留假设或转向"
    return dict(outcome=outcome, paired_range_us=[low, high], actual_us=actual,
                gain_pct=100 * (1 - actual / base), next_check=action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "review"))
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    one = json.loads(args.first.read_bytes())
    two = args.second.read_bytes()
    value = plan(one, two) if args.mode == "plan" else review(one, json.loads(two))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(value, ensure_ascii=False))

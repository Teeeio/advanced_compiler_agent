"""Prioritize whole-operator experiments. Forecasts never decide acceptance."""

import math
from collections import Counter


def _checks(case, actual, features):
    signals = case.get("signals", {})
    if not isinstance(signals, dict):
        raise ValueError("signals must be an object")
    for feature, flags in (
        ("routes", ("skewed", "single_token")),
        ("npu", ("independent_tiles",)),
    ):
        if feature in features and any(
            type(signals.get(k, False)) is not bool for k in flags
        ):
            raise ValueError(f"expected boolean signals for {feature}")
    if "routes" in features:
        expected = case.get("path", actual)
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError("invalid path")
        if actual == "unknown":
            yield "trace", "先核对实际调用栈和设备核记录，区分未识别路径与真实回退"
        elif actual != expected:
            yield "route_ab", f"保留原路径 {actual} 作对照，核实候选确实执行 {expected}"
        if signals.get("skewed"):
            yield "skew", "按实际行数交错分发冷热任务，对照分阶段与融合路径的整例耗时"
        if signals.get("single_token"):
            yield "direct", "试验跳过批量排序与回填，核对索引、权重及归约顺序"

    if "npu" in features:
        for used, limit in (("tasks", "cores"), ("resident_bytes", "capacity_bytes")):
            if used in signals or limit in signals:
                if any(
                    type(signals.get(k)) is not int or signals[k] <= 0
                    for k in (used, limit)
                ):
                    raise ValueError(
                        f"expected positive integers for {used} and {limit}"
                    )
        if "tasks" in signals:
            cores = signals["cores"]
            tail = signals["tasks"] % cores
            if tail:
                yield "tail", f"末轮仅 {tail}/{cores} 核有任务，试验拆分尾块并计入多余搬运"
        if "resident_bytes" in signals:
            if signals["resident_bytes"] > signals["capacity_bytes"]:
                yield "over_capacity", "片上容量不足，先缩小驻留区或减少缓冲级数再试"
            else:
                yield "reuse", "试验同核相邻块复用输入，核对生成代码的峰值占用和实际搬运"
        if signals.get("independent_tiles"):
            yield "overlap", "用双槽重叠下一块矩阵计算与前一块向量处理，检查读写同步"


def plan(rows, ideas, features):
    """Use validated baseline rows and signed end-to-end savings under fixed work.

    gain_pp is the estimated change in each operator's mean percentage points.
    pp_per_second sums these changes with equal operator weights per card second.
    """
    if features - {"priority", "routes", "npu"}:
        raise ValueError("unknown planning feature")
    if not isinstance(ideas, list):
        raise ValueError("ideas must be a list")
    baseline = {(r["op"], r["case_id"]): r for r in rows}
    counts = Counter(r["op"] for r in rows)
    output = []
    seen = set()
    for idea in ideas:
        if not isinstance(idea, dict):
            raise ValueError("expected an experiment")
        name, cost, cases = idea.get("id"), idea.get("cost"), idea.get("cases")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("expected a unique nonempty id")
        seen.add(name)
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0:
            raise ValueError(f"{name}: invalid card seconds")
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{name}: expected affected cases")

        entry = {"id": name}
        gains = Counter()
        checks = []
        remaining = set(baseline)
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError(f"{name}: expected a case")
            op, cid, saved = case.get("op"), case.get("case_id"), case.get("saved_us")
            key = op, cid
            if not (isinstance(op, str) and isinstance(cid, str) and key in remaining):
                raise ValueError(f"{name}: unknown or repeated case {key}")
            remaining.remove(key)
            row = baseline[key]
            if (
                type(saved) not in (int, float)
                or not math.isfinite(saved)
                or saved >= row["us"]
            ):
                raise ValueError(f"{name}: invalid saved_us for {key}")
            if "priority" in features:
                # Unaffected cases contribute zero, but still count in the denominator.
                gains[op] += row["score"] * saved / (row["us"] - saved) / counts[op]
            if features & {"routes", "npu"}:
                for kind, action in _checks(case, row["path"], features):
                    checks.append(dict(op=op, case_id=cid, kind=kind, action=action))
        if "priority" in features:
            entry.update(gain_pp=dict(gains), pp_per_second=sum(gains.values()) / cost)
        if features & {"routes", "npu"}:
            entry["checks"] = checks
        output.append(entry)

    if "priority" in features:
        output.sort(key=lambda item: item["pp_per_second"], reverse=True)
    return output

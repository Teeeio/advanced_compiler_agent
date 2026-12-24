"""Re-run the non-regression checks offline. No device or published measurements."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tilelang-mlir-ascend-950/.agents/tools"))
from operator_trial import compare, prepare, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--moe-data", type=Path, help="Optional local sweep*/run archive"
    )
    args = parser.parse_args()
    # Both variants share one row. This reference-only event protocol is not FFTS.
    table = ROOT / "operators/Conv2dFwdOp/perf/results.jsonl"
    arms = {"baseline": [], "optimized": []}
    for line in table.read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        for arm, rows in arms.items():
            record = pair["implementations"][arm]
            m = record["measurement"]
            if (
                m["protocol"] != "conv2d-npu-event-reference-v1"
                or not m["reference_only"]
            ):
                raise ValueError("Conv2d fixture protocol changed")
            rows.append(
                dict(
                    op="Conv2dFwdOp",
                    case_id=pair["case"],
                    identity=pair["seed"],
                    us=m["median_ms"] * 1000,
                    score=record["mfu"] * 100,
                    path=arm,
                )
            )
    if len({r["case_id"] for r in arms["baseline"]}) != 31:
        raise ValueError("Conv2d fixture coverage changed")
    conv = compare(arms["baseline"], arms["optimized"], 5)
    output = dict(
        mode="historical_replay", max_slowdown_pct=5, conv2d_event_reference=conv
    )
    if args.moe_data:
        ops = {}
        for op in ("FusedMoEExpertsFwdOp", "FusedMoEFwdOp"):
            inventory = json.loads(
                (ROOT / "operators" / op / "perf/per_case.json").read_bytes()
            )
            ops[op] = dict(metric="mbu", cases=[c["case"] for c in inventory["cases"]])
        spec = dict(
            model="historical_replay",
            budget=1,
            operators=ops,
            max_slowdown_pct=5,
            ideas=[],
        )
        output["moe_busy_union"] = {}
        for n in (
            3,
            4,
            5,
            6,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            19,
            20,
            21,
            26,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
        ):
            folder = args.moe_data / f"sweep{n}" / "run"
            trial = prepare(spec, folder / "ref", [])
            output["moe_busy_union"][str(n)] = review(
                trial, folder / ("proof" if n == 4 else "all")
            )
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

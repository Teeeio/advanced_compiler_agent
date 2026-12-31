"""Verify the original Round 11 candidate on the exact timed input generator."""

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys


SOURCE_REVISION = "7140715b152c6b15487b228c8cbc5f7314d53d07"
FILES = {
    "candidate/RoPEFwdOp.py": "04a2cddb836dd61673f62a02a8471cc6b8f634e2e0752f0a26a8cdb3c18b0636",
    "experiments/bench_one.py": "eec6f43f78432efd4b7871ae3cbacf811542a300fd82173084aae603367ef408",
    "experiments/measure_all.py": "98e8cf96b23fec33205ec8574a90224fe402d5c62241971111be612474ba5173",
    "suite.json": "738935986eefeb0b38d590f5546941bbd19e765be5d49081a260e07c83e39074",
}
PEAK_HBM = 1.6e12
PEAK_FLOPS = 3.784704e14


def verify_case(bench, mod, case, torch):
    case_id = case["case_id"]
    params = case["params"]
    geometry = bench.geometry(case_id)
    inputs = bench.make_inputs(case_id, seed=case["seed"])
    expected = mod.golden_rope_positions(*inputs, params)
    kernel = bench.build(mod, case_id)
    device_inputs = [value.to("npu:0") if value is not None else None for value in inputs]
    actual = mod._launch(kernel, *device_inputs, None, geometry["key_heads"])
    torch.npu.synchronize()

    atol, rtol = mod._TOLERANCE[params["dtype"]]
    errors = {}
    failures = []
    checked = 0
    for name, got, gold in zip(("query_out", "key_out"), actual, expected, strict=True):
        if gold is None:
            if got is not None:
                failures.append(f"{name}: unexpected output in query-only case")
            continue
        if got is None:
            failures.append(f"{name}: missing output")
            continue
        got = got.cpu()
        if got.shape == gold.shape:
            delta = (got.double() - gold.double()).abs()
            if torch.isfinite(delta).all():
                errors[name] = float(delta.max())
        try:
            torch.testing.assert_close(got, gold, atol=atol, rtol=rtol, equal_nan=True)
        except AssertionError as exc:
            failures.append(f"{name}: {exc}")
        else:
            checked += 1

    return {
        "op": "RoPEFwdOp",
        "case_id": case_id,
        "params": params,
        "seed": case["seed"],
        "status": "failed" if failures else "verified",
        "reason": "\n".join(failures),
        "backend": "ascend",
        "correctness": {
            "checked_outputs": checked,
            "total_outputs": 2 if geometry["key_heads"] else 1,
            "unchecked_reason": "\n".join(failures) or None,
            "max_abs_err": max(errors.values(), default=None),
        },
        "per_output_max_abs_err": errors,
        "tolerances": {"atol": atol, "rtol": rtol},
        "declared_bytes": case["declared_bytes"],
        "samples_ms": [],
        "records": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", action="append", metavar="CASE_ID")
    parser.add_argument("--check-bundle", action="store_true", help="Verify file hashes without importing NPU packages")
    args = parser.parse_args()
    bundle = args.bundle_dir.resolve()
    for path, expected in FILES.items():
        actual = hashlib.sha256((bundle / path).read_bytes()).hexdigest()
        if actual != expected:
            parser.error(f"{path}: SHA-256 does not match the pinned Round 11 bundle ({actual})")
    suite = json.loads((bundle / "suite.json").read_bytes())
    cases = {case["case_id"]: case for case in suite["cases"]}
    case_ids = list(dict.fromkeys(args.case or cases))
    if unknown := set(case_ids) - cases.keys():
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    if args.check_bundle:
        print(json.dumps({"artifact_sha256": FILES["candidate/RoPEFwdOp.py"], "cases": case_ids}))
        return 0
    if args.output is None:
        parser.error("--output is required for NPU verification")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]+", visible):
        parser.error("Set ASCEND_RT_VISIBLE_DEVICES to one confirmed, authorized card")

    import torch
    import torch_npu

    if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != "Ascend950PR_9579":
        parser.error("Expected exactly one visible Ascend950PR_9579")
    torch.npu.set_device(0)
    sys.path.insert(0, str(bundle / "experiments"))
    import bench_one as bench
    import tilelang

    mod = bench.load_module(str(bundle / "candidate/RoPEFwdOp.py"))
    cann = {module: torch_npu.utils.get_cann_version(module=module)
            for module in ("CANN", "RUNTIME", "COMPILER", "TOOLKIT", "OPP", "DRIVER")}
    if not all(isinstance(version, str) and version.strip() for version in cann.values()):
        parser.error(f"Incomplete CANN version record: {cann}")

    artifact = FILES["candidate/RoPEFwdOp.py"]
    report = {
        "mode": "correctness_only",
        "source_revision": SOURCE_REVISION,
        "separate_timing_required": True,
        "started_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "case_set": "rope-round11",
            "protocol": "development-only-unlocked",
            "metric": "msopprof_task_duration_ms",
            "warmup": 1,
            "repeats": 5,
            "flush_bytes": 0,
            "case_reduce": "median",
            "mbu_peak": PEAK_HBM,
            "mfu_peak": PEAK_FLOPS,
            "device": torch.npu.get_device_name(0),
            "visible_device": visible,
            "python": sys.version,
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "tilelang": tilelang.__version__,
            "cann": cann,
            "source_sha256": artifact,
            "artifact_sha256": artifact,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bench_one_sha256": FILES["experiments/bench_one.py"],
            "measure_all_sha256": FILES["experiments/measure_all.py"],
            "selected": [["RoPEFwdOp", case_id] for case_id in case_ids],
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    for case_id in case_ids:
        print(f"Verify {case_id}", flush=True)
        result = verify_case(bench, mod, cases[case_id], torch)
        report["cases"].append(result)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(f"  {result['status']}: {result['correctness']['max_abs_err']}", flush=True)
        if result["status"] == "failed":
            print(result["reason"], file=sys.stderr)
    return int(any(result["status"] == "failed" for result in report["cases"]))


if __name__ == "__main__":
    sys.exit(main())

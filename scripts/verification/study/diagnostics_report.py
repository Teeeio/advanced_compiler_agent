"""校验完整的 FFT / FLA 设备诊断，只发布结构化回执与独立台账索引。"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from . import delta_fla, fft_double, gla_fla
else:
    import delta_fla, fft_double, gla_fla


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2] / "reports/verification/910b2c-study"
INDEX = HERE.parent / "ledger/data/diagnostics.json"
FIELDS = "op case seed implementation status stage error max_output max_state".split()
HASH_FIELDS = FIELDS + ["tensor_sha256"]
MODULES = {"FFT": (fft_double,), "FLA": (gla_fla, delta_fla)}


def reconcile(kind, path):
    if kind == "FLA 零初态":
        remaining = {(delta_fla.OP, case, str(seed), "fla_zero")
                     for case, cfg in delta_fla.CASES.items() if not cfg["initial"] and cfg["shape"][1] != 1
                     for seed in (75, 193)}
    else:
        remaining = {(mod.OP, case, str(seed), impl)
                     for mod in MODULES[kind] for case in mod.CASES for seed in (75, 193)
                     for impl in (mod.variants(case) if kind == "FFT" else ("fla",))}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != HASH_FIELDS and not (kind == "FFT" and reader.fieldnames == FIELDS):
            raise ValueError("unexpected diagnostic columns")
        rows = list(reader)
    if len(rows) != len(remaining):
        raise ValueError(f"expected {len(remaining)} {kind} receipts")
    results = defaultdict(Counter)
    for row in rows:
        key = tuple(row[k] for k in FIELDS[:4])
        if key not in remaining or None in row or None in row.values():
            raise ValueError(f"unknown, duplicate or malformed {kind} receipt")
        remaining.remove(key)
        stage, status, error = row["stage"], row["status"], row["error"]
        digest = row.get("tensor_sha256", "")
        if kind != "FFT" and status == "matched":
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("missing or invalid FLA tensor digest")
        elif digest:
            raise ValueError("unexpected tensor digest")
        if stage not in ("transfer", "compute", "return", "compare"):
            raise ValueError("invalid diagnostic stage")
        if status == "matched":
            if stage != "compare" or error:
                raise ValueError("unverified match")
        elif status == "mismatch":
            if stage != "compare" or error != "AssertionError":
                raise ValueError("expected failed comparison")
        elif status == "error":
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", error) or (
                    stage == "compare" and error == "AssertionError"):
                raise ValueError("invalid error class")
            # 原文件只含异常类名，未知类名也不透传到公开报告。
            if error not in ("RuntimeError", "AssertionError", "ValueError", "TypeError", "NotImplementedError",
                             "ImportError", "ModuleNotFoundError", "AttributeError", "IndexError", "KeyError",
                             "OutOfMemoryError", "CompilationError", "MLIRCompilationError", "UnsupportedLanguageConstruct"):
                row["error"] = "OtherError"
        else:
            raise ValueError("invalid diagnostic status")
        if row["max_state"] and (kind == "FFT" or not row["max_output"]):
            raise ValueError("unexpected state comparison")
        for field in ("max_output",) if kind == "FFT" else ("max_output", "max_state"):
            raw = row[field]
            if status == "error" and not raw:
                continue
            if stage != "compare" or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?", raw):
                raise ValueError("missing or invalid comparison maximum")
            if not math.isfinite(float(raw)):
                raise ValueError("nonfinite comparison maximum")
            row[field] = str(float(raw))
        results[key[:2]][status] += 1
    index = {}
    for (op, case), counts in results.items():
        total, matched = sum(counts.values()), counts["matched"]
        if matched:
            status = "matched" if matched == total else "incomplete"
        else:
            status = "error" if counts["error"] else "mismatch"
        index.setdefault(op, {})[case] = dict(kind=kind, status=status, matched=matched, total=total)
    rows.sort(key=lambda r: (r["op"], r["case"], int(r["seed"]), r["implementation"]))
    return rows, index


def main(fft, fla, zero=None):
    # 核对两份完整诊断和台账身份后再写入，不接受冒烟子集或模糊别名。
    with (PUBLIC / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
        known = Counter((r["算子"], r["用例"]) for r in csv.DictReader(f))
    index, reports = {}, {}
    for kind, path in (("FFT", fft), ("FLA", fla)):
        rows, groups = reconcile(kind, path)
        if any(known[op, case] != 1 for op, cases in groups.items() for case in cases):
            raise ValueError("missing or ambiguous historical case")
        index.update(groups)
        reports[f"diagnostics-{kind.lower()}.csv"] = rows
    if zero is not None:
        extra, updated = reconcile("FLA 零初态", zero)
        failed = {(r["op"], r["case"], r["seed"]) for r in reports["diagnostics-fla.csv"]
                  if r["stage"] == "compute" and r["error"] == "MLIRCompilationError"}
        if failed != {(r["op"], r["case"], r["seed"]) for r in extra}:
            raise ValueError("zero-state recheck does not match FLA compilation failures")
        reports["diagnostics-fla-zero.csv"] = extra
        index[delta_fla.OP].update(updated[delta_fla.OP])
    for name, rows in reports.items():
        with (PUBLIC / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, Counter(r["status"] for r in rows))
    INDEX.write_text(json.dumps(index, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

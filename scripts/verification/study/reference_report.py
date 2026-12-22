"""Reconcile the device-only reference run with its frozen plan; no measurement or KB writes."""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2] / "reports/verification/910b2c-study"
INDEX = HERE.parent / "ledger/data/reference.json"
STATUSES = ("matched", "mismatch", "unchecked", "error", "timeout", "interrupted", "skipped")


def reconcile(plan, rows):
    remaining = {(r["op"], r["source"], r["case"], r["ledger"], str(r["size"])) for r in plan}
    if len(plan) != len(remaining) or len(rows) != len(plan):
        raise ValueError("incomplete or duplicate plan")
    refs = {}
    for row in rows:
        key = tuple(row[k] for k in ("op", "source", "case", "ledger", "size"))
        if key not in remaining or row["seed"] != "75" or row["status"] not in STATUSES:
            raise ValueError(f"unplanned reference {key}")
        remaining.remove(key)
        if row["status"] == "matched":
            if (row["stage"] != "compare" or row["kind"] not in ("exact", "custom")
                    or not int(row["checked"]) > 0 or row["checked"] != row["total"]
                    or not math.isfinite(float(row["max_abs"]))):
                raise ValueError(f"unverified output {key}")
        if row["ledger"]:
            group = refs.setdefault(row["op"], {})
            if row["ledger"] in group:
                raise ValueError("ambiguous ledger mapping")
            group[row["ledger"]] = row["status"]
    return refs


def publish(plan, path, name):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = reconcile(plan, rows)
    # Publish only structured diagnostics, never the raw exception or host output.
    fields = "op source case ledger size seed status stage reason kind checked total max_abs seconds".split()
    for r in rows:
        if not all(re.fullmatch(r"[A-Za-z_0-9.+-]{0,64}", r[k]) for k in fields[7:]):
            raise ValueError("unexpected diagnostic text")
    with (PUBLIC / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["op"], r["case"])))
    print(name, Counter(r["status"] for r in rows))
    print("matched operators", len({r["op"] for r in rows if r["status"] == "matched"}))
    return index


def main(plan_path, path, nsa):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    index = publish(plan, path, "reference.csv")
    if nsa:
        retry = [r for r in plan if r["op"] == "NSAVarlenFwdOp"]
        index.update(publish(retry, nsa, "nsa-recheck.csv"))
    with (PUBLIC / "cases.csv").open(encoding="utf-8-sig") as f:
        known = {(r["算子"], r["用例"]) for r in csv.DictReader(f)}
    if {(op, case) for op, cases in index.items() for case in cases} - known:
        raise ValueError("historical case not found")
    INDEX.write_text(json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                     encoding="utf-8", newline="\n")
    print("linked", Counter(s for group in index.values() for s in group.values()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)

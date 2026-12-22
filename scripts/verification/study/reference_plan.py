"""Match historical case identities to reviewed CPU workloads without launching a device."""
import csv
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from . import engram_bwd
    from .reference_smoke import ASCEND, GPU, OUTPUT, ROOT
else:
    import engram_bwd
    from reference_smoke import ASCEND, GPU, OUTPUT, ROOT


def canonical(name):
    return re.sub(r"(^|-)(bf16|fp16|fp32)(?=-|$)", lambda m: m[1] + {
        "bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[m[2]], name)


def specs(tree):
    sys.path.insert(0, str(ROOT / tree / "src"))
    from tileops.manifest import load_adts, load_manifest
    if tree == ASCEND:
        from tileops.manifest.workload import entry_plan, instantiate, DTYPE_BITS
    else:
        from tileops.manifest._workload import entry_plan, instantiate, DTYPE_BITS
    entries = load_manifest()
    selected = {r["op"] for r in csv.DictReader(OUTPUT.open(encoding="utf-8")) if r["source"] == tree}
    for op in sorted(selected):
        entry = entries[op]
        plan = entry_plan(op, entry, load_adts(), resolve=False)
        for i, spec in enumerate(entry["workloads"]):
            for j, dtype in enumerate(spec.get("dtype_cases", [{}])):
                call = instantiate(plan, spec, dtype, **({"metadata": False} if tree == GPU else {}))
                size = sum(math.prod(s) * DTYPE_BITS[d] // 8 for s, d in call.tensors.values())
                yield dict(op=op, source=tree, case=call.case_id, row=i, variant=j, size=size,
                           label=spec["label"], short="-".join([spec["label"], *dtype.values()]))


def match(names, candidates):
    mapped = {}
    for field in ("case", "short", "label"):
        choices = {}
        for r in candidates:
            choices.setdefault(canonical(r[field]), []).append(r)
        for label in names:
            hits = choices.get(canonical(label), [])
            if label not in mapped and len(hits) == 1:
                mapped[label] = hits[0]
    repeats = Counter(r["case"] for r in mapped.values())
    return {k: v for k, v in mapped.items() if repeats[v["case"]] == 1}


def build(matrix):
    cases = {}
    with matrix.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["910复验状态"] == "未测":
                cases.setdefault(r["算子"], []).append(r["用例"])
    inventory = {}
    for tree in (ASCEND, GPU):
        for r in json.loads(subprocess.check_output([sys.executable, "-B", __file__, tree])):
            inventory.setdefault(r["op"], []).append(r)
    plan = []
    for op, names in cases.items():
        specs = inventory[op]
        if op == engram_bwd.OP:
            # 同一报告混有前向、反向和解码。只有反向研究已核对的第二组属于本算子。
            names = [name for name in names if name in engram_bwd.CASES]
            backward = match([name.removesuffix(" #2") for name in names], specs)
            links = {name + " #2": row for name, row in backward.items()}
        else:
            links = match(names, specs)
        seen = {r["case"] for r in links.values()}
        plan.extend(dict(r, ledger=k) for k, r in links.items())
        if len(links) < len(names):
            plan.extend(dict(r, ledger="") for r in specs if r["case"] not in seen)
        print(op, len(links), len(names), len(specs), next((k for k in names if k not in links), "-"),
              next((r["case"] for r in specs if r["case"] not in seen), "-"))
    return sorted(plan, key=lambda r: r["size"])


if __name__ == "__main__":
    if sys.argv[1] in (ASCEND, GPU):
        print(json.dumps(list(specs(sys.argv[1]))))
    else:
        rows = build(Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT.with_name("cases.csv"))
        Path(sys.argv[1]).write_text(json.dumps(rows), encoding="utf-8")
        print("planned", len(rows))

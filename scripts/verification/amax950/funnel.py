"""Run from a fresh experiment directory. Never edit the reference checkout."""
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from operator_trial import FEATURES, prepare, review, write_plan

OP = "AmaxFwdOp"
SHAPES = {
    "long-seq-bfloat16": ((64, 32768), (1,), "bfloat16"),
    "3d-multidim-float16": ((4, 128, 4096), (0, 2), "float16"),
    "hidden-state-float16": ((2048, 4096), (1,), "float16"),
    "hidden-state-bfloat16": ((2048, 4096), (1,), "bfloat16"),
}
FULL = [*SHAPES, "mlp-intermediate-float32"]
KERNEL = Path("base/src/tileops/kernels/ascend/reduction/amax.py")
TARGET = 90
VARIANTS = {
    "pair": [FULL[0], FULL[3]], "stripe": [FULL[1]],
    "stream": FULL[:2], "burst": FULL[:2], "compact": list(SHAPES),
}


def render(source, routes):
    if not routes:
        return source
    table = {SHAPES[cid]: arm for cid, arm in routes.items()}
    modules = {"pair": "small", "stripe": "staged", "stream": "stream",
               "burst": "stream", "compact": "small", "packed": "writeback", "overlap": "writeback",
               "skew": "skew", "rotate": "skew", "spread": "spread", "even": "spread",
               "keep": "cache_policy", "prefetch": "cache_policy", "writehint": "cache_policy",
               "ahead": "ahead", "split": "ahead"}
    extra = ""
    required = {modules[arm] for arm in routes.values()}
    if required & {"skew", "spread", "cache_policy", "ahead"}:
        required.add("writeback")
    if "writeback" in required:
        required.update(("small", "stream"))
    # Inline dependencies before the kernels that use them. Preserve old source hashes.
    for name in ("small", "staged", "stream", "writeback", "skew", "spread", "cache_policy", "ahead"):
        if name not in required:
            continue
        body = Path(name + ".py").read_text()
        body = re.sub(r"^from (?:small|stream|writeback) import .*\n", "", body, flags=re.M)
        extra += "\n\n" + re.sub(r"\b(make|build)\b", rf"_{name}_\1", body)
    builders = ", ".join(f"{arm!r}: _{modules[arm]}_build" for arm in sorted(set(routes.values())))
    code = f"""
        self.variant = {table!r}.get((call.shape, call.axes, dtype)) if out == dtype and not call.keepdim else None
        if self.variant:
            builder = {{{builders}}}[self.variant]
            self.compiled = builder(call.m, call.n, dtype, self.variant)
            return
"""
    start = source.index("        # Few outputs")
    source = source[:start] + code + source[start:]
    marker = "        if self._library:\n            axes = self.call.axes"
    return source.replace(marker, "        if self.variant:\n            return self.compiled(x)\n" + marker) + extra


def measure(name, ids, repeats, source, routes, *, changes=None):
    folder = Path(name)
    folder.mkdir()
    KERNEL.write_text(render(source, routes))
    shutil.copyfile(KERNEL, folder / "amax.py")
    selected = [f"{arm}/{cid}" for cid, arm in (routes if changes is None else changes).items()]
    start = time.monotonic()
    print("START", name, time.strftime("%H:%M:%S"), flush=True)
    with (folder / "run.log").open("w") as log:
        rc = subprocess.run([sys.executable, "-u", "bench.py", name, str(repeats), ",".join(ids), *selected],
                            stdout=log, stderr=subprocess.STDOUT, timeout=275).returncode
    print("END", name, round(time.monotonic() - start, 1), "s", flush=True)
    if rc:
        print((folder / "run.log").read_text()[-1100:], flush=True)
        if repeats == 15 or not routes:
            raise RuntimeError(f"failed {name}")
        return {}
    results = {}
    for line in (folder / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        cid = row["case_id"]
        if cid in routes and routes[cid] != row["backend"]:
            raise ValueError("expected candidate was not executed")
        results[cid] = row
        print(cid, row["backend"], round(row["mbu_pct"], 3), flush=True)
    return results


def select(base, control, screens):
    routes = {}
    for cid in SHAPES:
        a, b = base[cid]["latency_ms"], control[cid]["latency_ms"]
        # With drift or an unconvincing short win, retain the original route.
        if max(a, b) > 1.05 * min(a, b):
            continue
        wins = {}
        for arm, rows in screens.items():
            if cid not in rows:
                continue
            m = rows[cid]
            if (statistics.median(m["samples_ms"]) < .98 * min(a, b)
                    and m["latency_ms"] < .98 * min(a, b)):
                wins[arm] = m["latency_ms"]
        if wins:
            routes[cid] = min(wins, key=wins.get)
    return routes


def main():
    shutil.copytree(sys.argv[1], "base")
    if hashlib.sha256(KERNEL.read_bytes()).hexdigest() != "e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff":
        raise ValueError("different reference source")
    source = KERNEL.read_text()
    base = measure("ref", FULL, 15, source, {})
    ideas = []
    for arm, ids in VARIANTS.items():
        for cid in ids:
            # A forecast only. Use a conservative fraction of the gap to peak.
            r = base[cid]
            saved = r["latency_ms"] * 1000 * max(0, 1 - r["mbu_pct"] / 100) * .5
            ideas.append(dict(id=f"{arm}/{cid}", cost=5, cases=[
                dict(op=OP, case_id=cid, saved_us=saved, path=arm)]))
    spec = dict(operators={OP: dict(metric="mbu", cases=FULL)}, model="fixed-tilelang-candidates",
                budget=len(ideas), ideas=ideas, max_slowdown_pct=5)
    trial = prepare(spec, Path("ref"), FEATURES)
    binding = write_plan(trial, Path("trial.json"))
    groups = {}
    for task in trial["scheduled"]:
        arm, cid = task.split("/")
        groups.setdefault(arm, []).append(cid)
    screens = {arm: measure(arm, ids, 3, source, dict.fromkeys(ids, arm)) for arm, ids in groups.items()}
    control = measure("control", list(SHAPES), 3, source, {})
    routes = select(base, control, screens)
    print("ROUTES", routes, flush=True)
    measure("final", FULL, 15, source, routes)
    identity = (binding["plan_sha256"], hashlib.sha256(KERNEL.read_bytes()).hexdigest()) if routes else None
    decision = review(trial, Path("final"), binding=identity)
    result = decision["operators"][OP]
    decision["target_pct"] = TARGET
    decision["target_met"] = result["score"] >= TARGET
    decision["promote_dev"] = decision["decision"] == "no_regression" and result["gain_pp"] > 0
    decision["routes"] = routes
    Path("decision.json").write_text(json.dumps(decision, indent=2))
    print("RESULT", decision["decision"], result["base"], result["score"], decision["reasons"])


if __name__ == "__main__":
    main()

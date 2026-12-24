"""Interleave Amax controls with R43 probes or R44–46 device kernels."""
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import bench
from funnel import FULL, KERNEL, OP, SHAPES, TARGET, measure, render
from operator_trial import FEATURES, prepare, review, write_plan

CURRENT = dict(zip(FULL, ("compact", "stream", "compact", "compact")))
ARTIFACT = "650206e633d34b90b4094cd76ffc908cb11c78e6717cafe1a4e30643f479a750"
CANDIDATES = {FULL[0]: ["packed", "overlap"], FULL[1]: ["packed"]}
PROBES = ("traffic", "scan")
if {"--placement", "--cache-policy", "--issue-ahead"}.intersection(sys.argv[1:]):
    CURRENT[FULL[0]] = "overlap"
    ARTIFACT = "3105beaabbf9f76e67a1343ca45a25fd40f12a24d8f62743b08f867d8f8055ca"
    CANDIDATES = {FULL[0]: ["skew", "rotate", "spread"], FULL[1]: ["even", "spread"]}
    PROBES = ()
    if "--issue-ahead" in sys.argv[1:]:
        CANDIDATES = {cid: ["ahead", "split"] for cid in FULL[:2]}
    elif "--cache-policy" in sys.argv[1:]:
        CANDIDATES = {cid: ["keep", "prefetch"] + (["writehint"] if cid in FULL[:2] else [])
                      for cid in SHAPES}


def summarize(blocks):
    """Each measurement block has the same number of samples."""
    summary, changes = {}, {}
    for cid, arms in CANDIDATES.items():
        means = {arm: [b["latency_ms"] * 1000 for b in blocks[cid][arm]]
                 for arm in ["current", *PROBES, *arms]}
        avg = {arm: statistics.mean(times) for arm, times in means.items()}
        wins = {arm: sum(b < a for a, b in zip(means["current"], means[arm], strict=True)) for arm in arms}
        choices = [arm for arm in arms if wins[arm] >= 4 and avg[arm] < .98 * avg["current"]]
        if choices:
            changes[cid] = min(choices, key=avg.get)
        summary[cid] = dict(us=avg, wins=wins, selected=changes.get(cid, CURRENT[cid]))
    return summary, changes


def screen():
    folder = Path("diagnostic")
    folder.mkdir()
    manifest, timer = bench.setup(folder, 3, list(CANDIDATES), [])
    import torch
    import traffic
    import writeback
    import skew
    import spread
    import cache_policy
    import ahead
    from benchmarks._cases.reduction import ENTRIES
    from benchmarks.api import Implementation
    from benchmarks.ascend.runner import benchmark_case
    from tileops.reduction import AmaxFwdOp

    env = json.loads((folder / "environment.json").read_bytes())
    if env["artifact_sha256"] != ARTIFACT:
        raise ValueError("unexpected reference artifact")
    checks, blocks = {}, {}
    for cid, arms in CANDIDATES.items():
        seed = int.from_bytes(hashlib.sha256(f"{OP}::{cid}".encode()).digest()[:4], "little")
        torch.manual_seed(seed)
        case = manifest[cid]
        op = AmaxFwdOp(**case.arguments)
        ref = ENTRIES[OP].binder(op, case)
        x, = case.inputs
        rows = x.shape[-2]
        cfg = (rows, x.numel() // rows, SHAPES[cid][2])
        fns = {"current": ref.run}
        for arm in PROBES:
            fns[arm] = traffic.build(*cfg, arm)
            expected = traffic.reference(x.cpu(), arm)
            torch.testing.assert_close(fns[arm](x).cpu().view(torch.int16), expected.view(torch.int16),
                                       rtol=0, atol=0)
        real = {"current": ref}
        for arm in arms:
            module = {"skew": skew, "rotate": skew, "spread": spread, "even": spread,
                      "ahead": ahead, "split": ahead,
                      "keep": cache_policy, "prefetch": cache_policy, "writehint": cache_policy}.get(arm, writeback)
            fns[arm] = module.build(*cfg, arm)
            real[arm] = Implementation(fns[arm])
        verified = benchmark_case(case, real, timer, name=cid, verify_only=True)
        for arm in real:
            bench.check_edges(op, x, run=fns[arm])
        checks[cid] = dict(seed=seed, verified=verified, probes_bitwise=list(PROBES),
                           bytes_in=x.numel()*x.element_size(), bytes_out=rows*x.element_size())
        print("VERIFIED", cid, list(fns), flush=True)
        blocks[cid] = {arm: [] for arm in fns}
        for i in range(5):
            order = list(fns)
            if i % 2:
                order.reverse()
            for arm in order:
                # Only the reference uses the operator dispatcher here.
                sample = timer.measure if arm == "current" else timer.sample
                result = sample(fns[arm], (x,), reset=None, name=f"{cid}/{i}/{arm}")
                if arm == "current" and result["backend"] != CURRENT[cid]:
                    raise ValueError("unexpected reference route")
                blocks[cid][arm].append(result)
                print("WINDOWS", cid, i, arm, round(result["latency_ms"] * 1000, 4), flush=True)
            (folder / "blocks.json").write_text(json.dumps(blocks))
        case._release()
    (folder / "checks.json").write_text(json.dumps(checks, indent=2))


def main(upstream):
    shutil.copytree(upstream, "base")
    source = KERNEL.read_text()
    if hashlib.sha256(render(source, CURRENT).encode()).hexdigest() != ARTIFACT:
        raise ValueError("reference differs from the frozen implementation")
    ref = measure("ref", FULL, 15, source, CURRENT, changes={})
    ideas = [dict(id=f"{arm}/{cid}", cost=10, cases=[
        dict(op=OP, case_id=cid, saved_us=ref[cid]["latency_ms"] * 100, path=arm)])
        for cid, arms in CANDIDATES.items() for arm in arms]
    spec = dict(operators={OP: dict(metric="mbu", cases=FULL)}, model="fixed-tilelang-candidates",
                budget=len(ideas), ideas=ideas, max_slowdown_pct=5)
    trial = prepare(spec, Path("ref"), FEATURES)
    plan = write_plan(trial, Path("trial.json"))
    subprocess.run([sys.executable, "-u", "diagnose.py", "--screen", *sys.argv[2:]], check=True, timeout=300)
    summary, changes = summarize(json.loads(Path("diagnostic/blocks.json").read_bytes()))
    result = dict(diagnostic=summary, changes=changes)
    Path("summary.json").write_text(json.dumps(result, indent=2))
    print("DIAGNOSTIC", json.dumps(result), flush=True)
    if not changes:
        print("RETAIN: no candidate won screening", flush=True)
        return
    measure("final", FULL, 15, source, CURRENT | changes, changes=changes)
    binding = (plan["plan_sha256"], hashlib.sha256(KERNEL.read_bytes()).hexdigest())
    outcome = review(trial, Path("final"), binding=binding)
    scores = outcome["operators"][OP]
    outcome.update(target_pct=TARGET, target_met=scores["score"] >= TARGET, routes=CURRENT | changes,
                   promote_dev=outcome["decision"] == "no_regression" and scores["gain_pp"] > 0)
    Path("decision.json").write_text(json.dumps(outcome, indent=2))
    print("RESULT", outcome["decision"], scores["base"], scores["score"], outcome["reasons"])


if __name__ == "__main__":
    if sys.argv[1] == "--screen":
        screen()
    else:
        main(sys.argv[1])

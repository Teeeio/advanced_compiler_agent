"""Offline replay of Amax screenings, retained routes and full-run MBU."""
import hashlib
import json
import runpy
import statistics
import sys
import unittest
import yaml
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tilelang-mlir-ascend-950/.agents/tools"))
import funnel


class FunnelTest(unittest.TestCase):
    def replay(self, samples, saved, *flags):
        with patch.object(sys, "argv", ["diagnose.py", *flags]):
            mode = runpy.run_path(str(HERE / "diagnose.py"))
        blocks = {}
        for cid, arms in samples.items():
            blocks[cid] = {}
            for arm, rounds in arms.items():
                self.assertEqual([len(r) for r in rounds], [3] * 5)
                blocks[cid][arm] = [{"latency_ms": statistics.mean(r)} for r in rounds]
        summary, changes = mode["summarize"](blocks)
        self.assertEqual(summary, saved["diagnostic"])
        self.assertEqual(changes, saved["changes"])
        return mode["CURRENT"] | changes

    def check_kernel(self, routes, folder, digest):
        source = ROOT / "TileOPs-ascend950" / funnel.KERNEL.relative_to("base")
        with chdir(HERE):
            code = funnel.render(source.read_text(encoding="utf-8"), routes)
        self.assertEqual(code, (folder / "candidate.py").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(code.encode()).hexdigest(), digest)

    def test_saved_measurements(self):
        for run in ("r41", "r42", "r43"):
            with self.subTest(run=run):
                folder = ROOT / "operators/AmaxFwdOp/experiments" / ("amax-950pr-" + run)
                decision = json.loads((folder / "decision.json").read_bytes())
                rows = [json.loads(line) for line in (folder / "results.jsonl").read_bytes().splitlines()]
                self.assertEqual([r["case"] for r in rows], funnel.FULL)
                screens = json.loads((folder / "screen.json").read_bytes())
                if run == "r43":
                    saved = json.loads((folder / "diagnostic.json").read_bytes())
                    routes = self.replay(screens, saved)
                    us = saved["diagnostic"][funnel.FULL[0]]["us"]
                    self.assertLess(us["traffic"], us["overlap"])
                    self.assertEqual(saved["changes"], {funnel.FULL[0]: "overlap"})
                    self.assertFalse(saved["scored"])
                else:
                    baseline = {r["case"]: {"latency_ms": statistics.mean(r["baseline_us"]) / 1000}
                                for r in rows}
                    for arm, samples in screens.items():
                        screens[arm] = {s["case_id"]: dict(s, latency_ms=statistics.mean(s["samples_ms"]))
                                        for s in samples}
                    control = screens.pop("control")
                    routes = funnel.select(baseline, control, screens)
                self.assertEqual(routes, decision["routes"])
                for r in rows:
                    self.assertEqual(r["candidate_backend"], routes.get(r["case"], r["baseline_backend"]))
                for label, field in (("base", "baseline_us"), ("score", "candidate_us")):
                    score = statistics.mean(r["io_bytes"] * 1e8 / 1.6e12 / statistics.mean(r[field])
                                            for r in rows)
                    self.assertAlmostEqual(score, decision["operators"][funnel.OP][label])
                self.assertEqual(score >= funnel.TARGET, decision["target_met"])
                if run in ("r42", "r43"):
                    spec = yaml.safe_load((folder / "experiment.yaml").read_text(encoding="utf-8"))
                    self.check_kernel(routes, folder, spec["candidate"]["artifact_sha256"])

    def test_placement_keeps_r43(self):
        self.check_retained("placement_screen.json", "--placement", 105)

    def test_cache_policy_keeps_r43(self):
        self.check_retained("cache_screen.json", "--cache-policy", 210)

    def check_retained(self, filename, flag, windows):
        saved = json.loads((HERE / filename).read_bytes())
        samples = saved["screen_ms"]
        routes = self.replay(samples, saved, flag)
        self.assertEqual(sum(len(arms) for arms in samples.values()) * 15, windows)
        self.assertEqual(saved["runs"]["diagnostic"]["windows"], windows)
        self.assertFalse(saved["runs"]["diagnostic"]["scored"])
        self.assertEqual(saved["changes"], {})
        self.assertEqual(saved["decision"], "retain_reference")
        self.assertEqual(routes, saved["routes"])
        folder = ROOT / "operators/AmaxFwdOp/experiments/amax-950pr-r43"
        self.check_kernel(routes, folder, saved["reference_sha256"])
        scores = []
        for cid, row in zip(funnel.FULL, saved["reference"], strict=True):
            self.assertEqual(row["case_id"], cid)
            self.assertEqual(row["backend"], routes.get(cid, "tree"))
            self.assertEqual(len(row["samples_ms"]), 15)
            if cid in samples:
                self.assertEqual(saved["checks"][cid]["verified"],
                                 {arm: {"correctness": row["correctness"]} for arm in samples[cid]})
            scores.append(1e5 * row["declared_bytes"] / 1.6e12 / statistics.mean(row["samples_ms"]))
        score = statistics.mean(scores)
        self.assertAlmostEqual(score, saved["runs"]["ref"]["mean_mbu_pct"])
        self.assertEqual(score >= funnel.TARGET, saved["target_met"])

    def test_three_wins_cannot_promote_even_with_fast_mean(self):
        with patch.object(sys, "argv", ["diagnose.py", "--placement"]):
            mode = runpy.run_path(str(HERE / "diagnose.py"))
        blocks = {cid: {arm: [{"latency_ms": 1}] * 5 for arm in ["current", *arms]}
                  for cid, arms in mode["CANDIDATES"].items()}
        blocks[funnel.FULL[0]]["rotate"] = [{"latency_ms": t} for t in (.5, .5, .5, 1.1, 1.1)]
        self.assertEqual(mode["summarize"](blocks)[1], {})

    def test_drift_and_lucky_sample_keep_original(self):
        base = dict.fromkeys(funnel.SHAPES, {"latency_ms": 10})
        a, b = funnel.FULL[:2]
        control = dict(base)
        control[a] = {"latency_ms": 11}
        screens = {"compact": {a: {"latency_ms": 7, "samples_ms": [7, 7, 7]},
                               b: {"latency_ms": 8, "samples_ms": [4, 10, 10]}}}
        self.assertEqual(funnel.select(base, control, screens), {})


if __name__ == "__main__":
    unittest.main()

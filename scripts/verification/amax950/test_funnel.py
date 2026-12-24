"""Offline replay of both screenings and the current frozen kernel."""
import hashlib
import json
import statistics
import sys
import unittest
import yaml
from contextlib import chdir
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tilelang-mlir-ascend-950/.agents/tools"))
import funnel


class FunnelTest(unittest.TestCase):
    def test_saved_measurements(self):
        for run in ("r41", "r42"):
            with self.subTest(run=run):
                folder = ROOT / "operators/AmaxFwdOp/experiments" / ("amax-950pr-" + run)
                decision = json.loads((folder / "decision.json").read_bytes())
                rows = [json.loads(line) for line in (folder / "results.jsonl").read_bytes().splitlines()]
                self.assertEqual([r["case"] for r in rows], funnel.FULL)
                baseline = {r["case"]: {"latency_ms": statistics.mean(r["baseline_us"]) / 1000}
                            for r in rows}
                screens = json.loads((folder / "screen.json").read_bytes())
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
                if run == "r42":
                    source = ROOT / "TileOPs-ascend950" / funnel.KERNEL.relative_to("base")
                    with chdir(HERE):
                        code = funnel.render(source.read_text(encoding="utf-8"), routes)
                    self.assertEqual(code, (folder / "candidate.py").read_text(encoding="utf-8"))
                    self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),
                                     yaml.safe_load((folder / "experiment.yaml").read_text(encoding="utf-8"))
                                     ["candidate"]["artifact_sha256"])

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

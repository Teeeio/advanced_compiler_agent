"""离线提交校验。运行 python -B scripts/test_submission.py。"""
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from generate_report import render


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        op = self.root / "operators/TestOp"
        op.mkdir(parents=True)
        (op / "MANIFEST.yaml").write_text("op: TestOp\ncategory: other\n", encoding="utf-8")
        self.folder = op / "experiments/demo"
        self.folder.mkdir(parents=True)
        (self.folder / "baseline.py").write_text("tile = 1\n", encoding="utf-8")
        (self.folder / "candidate.py").write_text("tile = 2\n", encoding="utf-8")
        (self.folder / "raw.json").write_text("{}", encoding="utf-8")
        path = self.folder.relative_to(self.root).as_posix()
        self.experiment = {
            "operator": "TestOp", "id": "demo", "kind": "measurement", "owner": "tester",
            "change": "double tile size", "expected_cases": ["fast", "slow"],
            "baseline": {"commit": "a" * 40, "path": f"{path}/baseline.py"},
            "candidate": {"commit": "b" * 40, "path": f"{path}/candidate.py"},
            "correctness": "synthetic reference", "precision": "no GPU in fixture",
            "limitations": "synthetic data", "evidence": [f"{path}/raw.json"],
        }
        env = {
            "device": "Ascend950PR_9579", "cann": "9.2.1", "driver": "fixture",
            "torch": "2.13.0", "torch_npu": "2.13.0rc1", "tilelang": "0.1.15",
            "protocol": "synthetic-v1", "timing": "3 paired samples", "clock_locked": False,
            "exclusive": True, "compute_peak_ops_s": 10**9, "bandwidth_bytes_s": 10**9,
            "flops_basis": "synthetic", "bytes_basis": "synthetic",
        }
        self.env = env
        self.experience = {
            "status": "pending_validation", "hypothesis": "fewer loads", "action": "larger tile",
            "scope": "TestOp", "observation": "slow regressed", "risks": "memory pressure",
            "next_test": "repeat both cases",
        }
        params = {"dtype": "bfloat16", "status": "paired", "seed": 0, "input_sha256": [],
                  "flops": 1000, "io_bytes": 512}
        self.rows = [
            dict(params, case="fast", shape=[128], baseline_us=[130, 30, 800], candidate_us=[18, 160, 65]),
            dict(params, case="slow", shape=[256], baseline_us=[99, 20, 9], candidate_us=[60, 100, 20]),
        ]

    def report(self):
        (self.folder / "environment.json").write_text(json.dumps(self.env), encoding="utf-8")
        (self.folder / "experiment.yaml").write_text(yaml.safe_dump(self.experiment), encoding="utf-8")
        (self.folder / "experience.yaml").write_text(yaml.safe_dump(self.experience), encoding="utf-8")
        records = "".join(json.dumps(row) + "\n" for row in self.rows)
        (self.folder / "results.jsonl").write_text(records, encoding="utf-8")
        return render(self.folder, self.root)

    def test_ratio_of_medians_includes_regression(self):
        report = self.report()
        self.assertIn("130.000 | 65.000 | 2.000×", report)
        self.assertIn("20.000 | 60.000 | 0.333×", report)
        self.assertIn("1 例回退", report)
        self.assertIn("整体加速比 1.200×", report)  # (130 + 20) / (65 + 60)

    def test_equal_weight_means_and_partial_run(self):
        self.experiment.update(mean_case_metric="MBU", development_target_pct=90)
        self.rows[0].update(baseline_us=[1, 1, 4], candidate_us=[1, 1, 1], io_bytes=1000)
        self.rows[1].update(baseline_us=[4]*3, candidate_us=[4]*3, io_bytes=2000)
        report = self.report()
        self.assertIn("等权平均 MBU　50.0000% → 75.0000%", report)
        self.assertNotIn("MFU >", report)
        self.experiment["mean_case_metric"] = "MFU"
        self.assertIn("等权平均 MFU　37.5000% → 62.5000%", self.report())
        self.rows[1].update(status="failed", reason="test", baseline_us=[], candidate_us=[])
        self.assertIn("用例不完整", self.report())
        self.assertNotIn("等权平均", self.report())

    def test_unmeasured_case_stays_visible_but_out_of_totals(self):
        self.experiment["expected_cases"].append("queued")
        self.rows.append(dict(self.rows[0], case="queued", shape=[512], status="unmeasured",
                              reason="no free device", baseline_us=[], candidate_us=[]))
        report = self.report()
        self.assertIn("`queued` · 未测 · no free device", report)
        self.assertIn("3 例中 2 例可比", report)
        self.assertIn("整体加速比 1.200×", report)

    def test_invalid_sample(self):
        for field in ("baseline_us", "candidate_us"):
            original = self.rows[0][field][0]
            for value in (0, -1, True, float("inf"), float("nan")):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "有限正数"):
                    self.rows[0][field][0] = value
                    self.report()
            self.rows[0][field][0] = original

    def test_invalid_sample_counts(self):
        for baseline, candidate in (([1, 2], [2, 3]), ([1, 2, 3], [1, 2, 3, 4])):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, "样本数"):
                self.rows[0].update(baseline_us=baseline, candidate_us=candidate)
                self.report()

    def test_duplicate_case(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.report()

    def test_missing_case(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "漏报"):
            self.report()

    def test_experience_cannot_approve_itself(self):
        self.experience["status"] = "approved"
        with self.assertRaisesRegex(ValueError, "pending_validation"):
            self.report()

    def test_threshold_belongs_to_target_device_only(self):
        self.rows[0]["flops"] = 58500  # 65 µs × 1e9 ops/s × 90%
        report = self.report()
        self.assertIn("90.000% | +0.000", report)
        self.assertIn("**0/2**", report)
        self.env["device"] = "Ascend910B"
        self.assertIn("不套用 950PR 验收线", self.report())


if __name__ == "__main__":
    unittest.main()

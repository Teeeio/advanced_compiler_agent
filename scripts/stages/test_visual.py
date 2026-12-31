"""Rendering, version isolation and PR publication, without a device or network."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import ci
from check import CASES, active_case_set, check, development_cases
from report import auto_note, operator_report, pending_report
from test_check import OP, fixture, sample
from visual import overview_svg


class VisualTest(unittest.TestCase):
    def test_preview_and_published_links(self):
        row, results, lesson = check(OP, fixture("candidate", sample()))
        row.update(owner='<script>&"\x01', summary="改动：复用输入。", blocker="距目标还差 3 个百分点。受启动开销限制。")
        self.assertEqual(auto_note(row), "本轮　复用输入 · 瓶颈　受启动开销限制")
        image = overview_svg(row, results)
        self.assertNotIn("<script", image)
        self.assertIn("&lt;script&gt;", image)
        self.assertIn("+1.000", image)
        self.assertTrue(all(cid in image for cid in CASES[OP]))
        self.assertIn("(overview.svg)", operator_report(row, CASES[OP], results, lesson))
        row.update(commit="a"*40, updated="2026-12-30")
        self.assertIn(f"(../versions/{OP}/{row['commit']}.svg)", operator_report(row, CASES[OP], results, lesson))

    def test_coverage_and_metrics(self):
        for stage, records in (("migration", []), ("correctness", [dict(sample()[0], status="verified")]),
                               ("optimization", sample(50)[:2])):
            row, results, _ = check(OP, fixture(stage, records))
            image = overview_svg(row, results)
            self.assertIn("待补齐", image)
            labels = [node.text for node in ElementTree.fromstring(image).findall("{*}text")]
            self.assertEqual(labels[labels.index("相对目标 90% · 百分点") + 1], "—")
            if stage == "correctness":
                self.assertIn("仅验证", image)
        row, results, _ = check(OP, fixture("optimization", sample(73)))
        row.update(metric="MFU", target=80, score=86)
        for r in results.values():
            r["mfu_pct"] = 86
        image = overview_svg(row, results)
        self.assertIn("全量平均 MFU", image)
        self.assertIn("+6.000", image)
        self.assertNotIn("73.000%", image)

    def test_historical_and_active_case_sets_in_reports(self):
        op = "RoPEFwdOp"
        case_set = active_case_set(op)
        legacy_cases = development_cases(op, case_set)
        historical_id, legacy_id = next(iter(CASES[op])), next(iter(legacy_cases))
        row, results, lesson = check(OP, fixture("migration", []))
        row.update(operator=op, total=len(CASES[op]))

        self.assertIn(historical_id, overview_svg(row, results))
        self.assertNotIn(legacy_id, overview_svg(row, results))

        row.update(case_set=case_set, total=len(legacy_cases))
        image = overview_svg(row, results)
        self.assertIn(case_set, image)
        self.assertIn(legacy_id, image)
        self.assertNotIn(historical_id, image)
        self.assertIn("中位数", operator_report(row, legacy_cases, results, lesson))
        self.assertIn(f"`{case_set}`", pending_report(op))

    def test_batch_does_not_drop_intermediate_versions(self):
        sha1, sha2 = "1"*40, "2"*40
        commits = [dict(sha=sha, commit={"committer": {"date": "2026-12-30"}}) for sha in (sha2, sha1)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(ci, "TemporaryDirectory") as directory, \
                patch.object(ci, "git", return_value=b""), patch.object(ci, "api", return_value=commits), \
                patch.object(ci, "fetch", side_effect=lambda ref: ref), patch.object(ci, "RULES", {OP: {}}), \
                patch.object(ci, "snapshots", side_effect=[{OP: fixture("optimization", sample(78))},
                                                          {OP: fixture("optimization", sample(71))}]):
            directory.return_value.__enter__.return_value = tmp
            ci.publish()
            reports = Path(tmp) / "reports"
            for sha, score in ((sha1, "71.000%"), (sha2, "78.000%")):
                svg = reports / "versions" / OP / f"{sha}.svg"
                self.assertIn(score, "".join(ElementTree.parse(svg).getroot().itertext()))
            self.assertIn(sha2 + ".svg", (reports / "operators" / f"{OP}.md").read_text("utf8"))
            row = json.loads((reports / "progress.json").read_bytes())["operators"][0]
            self.assertEqual((row["commit"], row["score"]), (sha2, 78))
            self.assertEqual(row["auto_note"], auto_note(row))
            self.assertEqual(list(ci.changed_versions(sha2, OP, sha1)), [(sha2, "2026-12-30")])

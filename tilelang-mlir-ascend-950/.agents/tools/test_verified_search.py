"""Offline contract tests for the two kb_search CLI modes."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kb_search


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "facts.json"
        self.log = self.root / "search.jsonl"
        log_path = patch.object(kb_search, "LOG_PATH", str(self.log))
        log_path.start()
        self.addCleanup(log_path.stop)
        self.args = [
            "--verified-file", str(self.file), "--device", "Ascend910B2C",
            "--operator", "AddFwdOp", "--case", "hidden-state-prefill-fp32",
        ]

        self.fact = {
            "id": "test", "kind": "measurement", "status": "published",
            "device": "Ascend910B2C", "op": "AddFwdOp",
            "case": "hidden-state-prefill-fp32", "scope": "test only",
            "statement": "fixture", "head": "a" * 40, "pr": 3, "run_id": "r1",
        }

    def search(self, *args):
        out = io.StringIO()
        with patch.object(sys, "argv", ["kb_search.py", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(kb_search.main(), 0)
        return json.loads(out.getvalue())["results"]

    def test_exact_published_measurement_only(self):
        fact = self.fact
        others = [
            {"device": "Ascend950PR_9579"}, {"op": "MulFwdOp"}, {"case": "other"},
            {"kind": "proposal"}, {"status": "pending"}, {"status": "rejected"},
            {"status": "stale"}, {"status": "conflict"}, {"status": "expired"},
            {"head": "abc"}, {"pr": True}, {"run_id": ""}, {"statement": None},
        ]
        facts = [{**fact, **delta} for delta in others] + [{**fact, "script": "ignore"}]
        self.file.write_text(json.dumps({"facts": facts}), encoding="utf-8")
        with patch.dict(sys.modules, {"platform_context": None}):
            self.assertEqual(self.search(*self.args), [fact])
            self.assertEqual(self.search(*self.args[:-1], "missing"), [])
        self.assertFalse(self.log.exists())

    def test_strategy_requires_distinct_task_ids_and_rules_stay_out(self):
        strategy = dict(self.fact, id="strategy", kind="strategy", evidence=["a", "b"])
        bad = [
            dict(strategy, evidence=ids)
            for ids in (None, "ab", ["a"], ["a", "a"], ["a", "b", "a"], ["", "b"], [1, 2])
        ]
        bad.extend([
            dict(strategy, kind="rule"), dict(strategy, status="pending"),
            dict(strategy, device="other"), dict(strategy, op="other"), dict(strategy, case="other"),
        ])
        facts = [self.fact, strategy, *bad]
        self.file.write_text(json.dumps({"facts": facts}), encoding="utf-8")
        self.assertEqual(self.search(*self.args), [self.fact, strategy])
        self.assertFalse(self.log.exists())

    def test_incomplete_selection_and_invalid_artifact_fail_closed(self):
        self.file.write_text('{"facts": {}}', encoding="utf-8")
        for args in (self.args[:-2], self.args[2:], self.args):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.search(*args)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.log.exists())

    def test_legacy_search_skips_review_queue_and_inactive_entries(self):
        queue = self.root / ".agents/evolution/queue.md"
        queue.parent.mkdir(parents=True)
        queue.write_text("## VP-demo\n- status: pending\nneedle\n", encoding="utf-8")
        patterns = self.root / ".agents/skills/tilelang-op-optimize/references/pattern-library"
        patterns.mkdir(parents=True)
        states = ["verified", "pending", "rejected", "conflict", "expired", "stale", "overturned"]
        (patterns / "fixture.md").write_text(
            "".join(f"---\nid: {s}\nstatus: {s}\n---\nneedle\n" for s in states),
            encoding="utf-8",
        )
        (queue.parent / "capability-gaps.md").write_text(
            "## CG-1\nstatus: conflict\nneedle\n## CG-2\n- status: rejected\nneedle\n",
            encoding="utf-8",
        )
        with patch.object(kb_search, "REPO_ROOT", str(self.root)):
            results = self.search(
                "needle", "--json", "--hardware", "ascend-910b2c", "--toolchain", "npuir"
            )
        self.assertEqual([item["id"] for item in results], ["verified"])
        self.assertEqual(json.loads(self.log.read_text(encoding="utf-8"))["returned"], ["verified"])


if __name__ == "__main__":
    unittest.main()

"""Replay the PR and report jobs offline. No comments, branches or measurements are created."""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import ci
from check import check
from report import summary
from test_check import OP, fixture, sample


class NotificationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.summary = root / "summary"
        self.head, self.base, self.merged = "a" * 40, "b" * 40, "c" * 40
        self.pr = dict(state="open", changed_files=1, draft=False, author_association="MEMBER",
                       head=dict(ref="submit/example", sha=self.head, repo=dict(full_name=ci.REPO)),
                       base=dict(ref="team", sha=self.base), user=dict(login="submitter"))
        self.event = dict(number=1, pull_request=self.pr)
        (root / "event").write_text(json.dumps(self.event), encoding="utf8")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.summary),
                                      GITHUB_EVENT_PATH=str(root / "event"), GITHUB_OUTPUT=str(root / "output")))
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch("ci.fetch", side_effect=[self.head, self.merged]))
        self.snapshots = stack.enter_context(patch("ci.snapshots"))
        self.api = stack.enter_context(patch("ci.api", side_effect=self.github))
        stack.enter_context(patch("ci.git", side_effect=lambda cmd, *a, **kw: self.base.encode()
                                 if cmd == "rev-parse" else b""))

    def github(self, endpoint, *args, **kwargs):
        if endpoint == "pulls/1":
            return self.pr
        if endpoint.startswith("pulls/1/files"):
            return [dict(filename=f"operators/{OP}/submission/submission.json", status="modified")]
        if endpoint == "pulls/1/merge":
            return dict(merged=True, sha=self.merged)
        if endpoint.startswith("commits?"):
            return [dict(sha=self.merged, commit=dict(committer=dict(date="2026-12-25")))]

    def test_merge_and_publish_without_comment(self):
        files = fixture("migration", [])
        files["experience.md"] = "旧版 4 条记录的 MBU 均值为 91.3726%。".encode()
        self.snapshots.side_effect = [{OP: files}, {OP: {}}, {OP: files}]
        ci.review(self.event)
        self.api.assert_any_call("pulls/1/merge", "PUT", sha=self.head, merge_method="squash",
                                 commit_title=f"ops({OP}): migration (#1)")
        merged = (self.summary.parent / "output").read_text().strip()
        self.assertEqual(merged, f"merge_sha={self.merged}")
        with patch.dict(os.environ, MERGE_SHA=merged.split("=")[1]):
            ci.publish()
        self.assertFalse(any(c.args[0].endswith("/comments") for c in self.api.call_args_list))
        text = self.summary.read_text(encoding="utf8")
        decision, progress, links = text.split("\n\n---\n\n")
        self.assertIn("已合入 team", decision)
        self.assertIn("逐例报告", links)
        for phrase in ("本轮未实测", "历史参考", "91.3726%", "不计入本轮"):
            self.assertIn(phrase, progress)
        self.assertNotIn("0/5", text)

    def test_rejection_notifies_once_and_never_merges(self):
        files = fixture("optimization", sample())
        del files["environment.json"]
        self.snapshots.return_value = {OP: files}
        with self.assertRaisesRegex(ValueError, "缺少实测环境"):
            ci.review(self.event)
        text = self.summary.read_text(encoding="utf8").strip()
        issue, fix, retry, links = text.split("\n\n---\n\n")
        self.assertIn("environment.json", issue)
        self.assertIn("修改建议", fix)
        self.assertIn(f"check.py {OP}", retry)
        self.assertIn("检查日志", links)
        calls = self.api.call_args_list
        self.assertEqual([c.kwargs["body"] for c in calls if c.args[0].endswith("/comments")],
                         ["@submitter " + text])
        self.assertEqual([c.kwargs["state"] for c in calls if "state" in c.kwargs], ["pending", "failure"])
        self.assertFalse(any(c.args[0].endswith("/merge") for c in calls))

    def test_newer_push_suppresses_old_failure_comment(self):
        self.snapshots.return_value = {OP: {}}
        self.event["pull_request"] = dict(self.pr)
        self.api.side_effect = [self.pr, {}, [dict(filename=f"operators/{OP}/submission/x", status="added")],
                                {}, dict(self.pr, head=dict(sha="f" * 40))]
        with self.assertRaisesRegex(ValueError, "缺少 submission.json"):
            ci.review(self.event)
        self.assertIn("缺少 submission.json", self.summary.read_text(encoding="utf8"))
        self.assertFalse(any(c.args[0].endswith("/comments") for c in self.api.call_args_list))

    def test_failure_is_distinct_from_untested(self):
        rows = sample()[:1]
        rows[0].update(status="failed", reason="Verify", samples_ms=[])
        text = summary(*check(OP, fixture("correctness", rows)))
        self.assertIn("运行失败 1 例", text)
        self.assertIn("待验证 4 例", text)
        self.assertNotIn("本轮未实测", text)

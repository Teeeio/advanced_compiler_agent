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
from check import active_case_set, check, development_cases
from development_profiles import PROFILES
from report import summary
from test_check import OP, development_fixture, fixture, sample


class NotificationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.summary = root / "summary"
        self.head, self.base, self.merged = "a" * 40, "b" * 40, "c" * 40
        self.pr = dict(state="open", changed_files=1, draft=False, author_association="MEMBER",
                       node_id="PR_example", body="## 问题反馈\n\n- 暂无",
                       head=dict(ref="submit/example", sha=self.head, repo=dict(full_name=ci.REPO)),
                       base=dict(ref="team", sha=self.base), user=dict(login="submitter"))
        self.event = dict(number=1, pull_request=self.pr)
        (root / "event").write_text(json.dumps(self.event), encoding="utf8")
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.summary),
                                      GITHUB_EVENT_PATH=str(root / "event"), GITHUB_OUTPUT=str(root / "output")))
        stack.enter_context(redirect_stdout(StringIO()))
        # The unversioned gate fixtures exercise the compatibility path.
        stack.enter_context(patch.dict(PROFILES, {op: v for op, v in PROFILES.items() if op != OP}, clear=True))
        stack.enter_context(patch("ci.fetch", side_effect=[self.head, self.base, self.merged]))
        self.snapshots = stack.enter_context(patch("ci.snapshots"))
        self.api = stack.enter_context(patch("ci.api", side_effect=self.github))
        stack.enter_context(patch("ci.git", side_effect=lambda cmd, *a, **kw: self.base.encode()
                                 if cmd == "rev-parse" or a == ("origin", "refs/heads/team") else b""))

    def github(self, endpoint, *args, **kwargs):
        if endpoint == "pulls/1":
            return self.pr
        if endpoint.startswith("pulls/1/files"):
            return [dict(filename=f"operators/{OP}/submission/submission.json", status="modified")]
        if endpoint == "graphql":
            self.assertEqual(args, ("POST",))
            return {"data": {"mergePullRequest": {"pullRequest": {
                "merged": True, "mergeCommit": {"oid": self.merged},
            }}}}
        if endpoint.startswith("issues/1/comments?"):
            return []
        if endpoint.startswith("commits?"):
            return [dict(sha=self.merged, commit=dict(committer=dict(date="2026-12-25")))]

    def test_merge_and_publish_without_comment(self):
        files = fixture("migration", [])
        files["experience.md"] = "旧版 4 条记录的 MBU 均值为 91.3726%。".encode()
        self.snapshots.side_effect = [{OP: files}, {OP: {}}, {OP: files}]
        ci.review(self.event)
        merge, = [call for call in self.api.call_args_list if call.args[0] == "graphql"]
        self.assertEqual(merge.kwargs["variables"]["input"], {
            "pullRequestId": self.pr["node_id"], "expectedHeadOid": self.head,
            "mergeMethod": "SQUASH", "commitHeadline": f"ops({OP}): migration (#1)",
            "commitBody": "算子问题 v1 · AscendNPU-IR\n\n## 问题反馈\n- 暂无",
        })
        merged = (self.summary.parent / "output").read_text().strip()
        self.assertEqual(merged, f"merge_sha={self.merged}")
        with patch.dict(os.environ, MERGE_SHA=merged.split("=")[1]):
            ci.publish()
        self.assertFalse(any(c.args[0].endswith("/comments") for c in self.api.call_args_list))
        text = self.summary.read_text(encoding="utf8")
        self.assertTrue(text.startswith(f"## {OP} · 已合入 team"))
        current, links = text.split("\n\n---\n\n")
        self.assertIn("本次未提交实测结果（共 5 例）", current)
        for phrase in ("历史参考", "<details>", "91.3726%", "下一步", "0/5", "目标", "进度表", "服务器复验"):
            self.assertNotIn(phrase, text)
        self.assertIn(f"[本次逐例报告]({ci.WEB}/blob/{self.base}/reports/operators/{OP}.md)", links)
        self.assertIn(f"[版本 {self.merged[:8]}]({ci.WEB}/commit/{self.merged})", links)
        self.assertIn("检查日志", links)
        self.assertIn("91.3726%", summary(*check(OP, files)))

    def test_switch_rejects_unversioned_pr_and_merges_matching_evidence(self):
        op = "RoPEFwdOp"
        case_set = active_case_set(op)
        files = development_fixture(op)
        old = fixture("migration", [])
        meta = dict(json.loads(old["submission.json"]), operator=op)
        old["submission.json"] = json.dumps(meta).encode()
        cid = next(iter(development_cases(op, case_set)))
        self.pr["body"] = "## 问题反馈\n- 并行调度 | 待验证 | " + cid + " | 尾波需要核对 | 保留当前测量 | 对照分块配置"
        self.snapshots.side_effect = [{op: old}]
        self.api.side_effect = lambda endpoint, *args, **kwargs: (
            [dict(filename=f"operators/{op}/submission/submission.json", status="modified")]
            if endpoint.startswith("pulls/1/files") else self.github(endpoint, *args, **kwargs))
        with self.assertRaisesRegex(ValueError, f"声明 case_set={case_set}"):
            ci.review(self.event)
        self.assertIn(case_set, self.summary.read_text(encoding="utf8"))
        self.assertFalse(any(c.args[0] == "graphql" for c in self.api.call_args_list))
        # Rewind the mocked Git responses for the repaired PR.
        self.snapshots.side_effect = [{op: files}, {op: {}}]
        with patch("ci.fetch", side_effect=[self.head, self.base, self.merged]):
            ci.review(self.event)
        merge, = [c for c in self.api.call_args_list if c.args[0] == "graphql"]
        self.assertIn(f" · {case_set}\n", merge.kwargs["variables"]["input"]["commitBody"])

    def test_checked_without_merge(self):
        self.snapshots.side_effect = [{OP: fixture("migration", [])}, {OP: {}}]
        self.pr["draft"] = True
        self.pr["head"]["ref"] = "test/preview"
        ci.review(self.event)
        text = self.summary.read_text(encoding="utf8")
        for phrase in ("未自动合并", "未合并原因", "草稿", "submit/", "检查日志", self.head):
            self.assertIn(phrase, text)
        for phrase in ("已合入", "逐例报告", "进度表", "Ready for review", "请联系", "提交规则", "下一步"):
            self.assertNotIn(phrase, text)
        self.assertFalse(any((c.args[0] == "graphql" or c.args[0].endswith("/comments")) for c in self.api.call_args_list))

    def test_score_is_separate_from_merge_and_acceptance(self):
        row, results, _ = check(OP, fixture("optimization", sample(76)))
        row.update(status="blocked", blocker="等待空闲设备", next="重测\n长序列", best=99)
        text = ci.confirmation(row, results)
        self.assertIn("已合入 team", text)
        self.assertIn("| **76.000%** | ≥ 90% | 5/5 | 5/5 |", text)
        self.assertIn("还差 14.000 个百分点", text)
        self.assertIn("S3 性能优化 · 阻塞", text)
        for phrase in ("等待空闲设备", "重测", "下一步", "99.000%", "服务器复验"):
            self.assertNotIn(phrase, text)

        row, results, _ = check(OP, fixture("candidate", sample(91)))
        row.update(status="review")
        text = ci.confirmation(row, results)
        self.assertIn("平均 MBU 达到目标", text)
        self.assertIn("待正式验收", text)
        self.assertNotIn("已验收", text)

    def test_partial_coverage_only_shows_current_counts(self):
        rows = sample(99)[:3]
        rows[1].update(status="verified")
        rows[2].update(status="failed", reason="Verify", samples_ms=[])
        row, results, _ = check(OP, fixture("optimization", rows))
        row.update(metric="MFU", target=50, route="OpenTileIR")
        text = ci.confirmation(row, results)
        for phrase in ("OpenTileIR", "正确性通过 2/5", "性能实测 1/5", "运行失败 1 例",
                       "待验证 2 例"):
            self.assertIn(phrase, text)
        for phrase in ("%", "平均", "目标", "未提交实测结果", "下一步"):
            self.assertNotIn(phrase, text)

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
        self.assertIn(f"submit.py {OP}", retry)
        self.assertIn("检查日志", links)
        self.assertIn(self.head, links)
        for phrase in ("--seal", "原 PR 分支", "提交规则", "逐例报告"):
            self.assertNotIn(phrase, text)
        calls = self.api.call_args_list
        self.assertEqual([c.kwargs["body"] for c in calls if c.args[0].endswith("/comments")],
                         ["@submitter " + text])
        self.assertEqual([c.kwargs["state"] for c in calls if "state" in c.kwargs], ["pending", "failure"])
        self.assertFalse(any(c.args[0] == "graphql" for c in calls))

    def personal_source(self):
        self.pr.update(user=dict(id=154060275, login="submitter"), author_association="FIRST_TIME_CONTRIBUTOR")
        self.pr["head"]["repo"] = dict(full_name="submitter/project", id=1512411593,
                                       owner=dict(id=154060275, type="User"))

    def test_member_personal_source_and_registered_upstream(self):
        self.personal_source()
        self.pr["head"]["repo"]["id"] = 77
        self.assertFalse(ci.trusted(self.pr))
        self.pr["author_association"] = "COLLABORATOR"
        self.assertTrue(ci.trusted(self.pr))
        self.pr["head"]["repo"]["owner"]["id"] = 999
        self.assertFalse(ci.trusted(self.pr))
        self.pr["author_association"] = "CONTRIBUTOR"
        self.pr["user"]["id"] = 307502511
        self.pr["head"]["repo"].update(fork=False, id=1472919811, owner=dict(id=307502511, type="User"))
        self.assertTrue(ci.trusted(self.pr))

    def test_registered_team_fork_is_limited_to_verified_pair(self):
        self.personal_source()
        self.pr["user"]["id"] = self.pr["head"]["repo"]["owner"]["id"] = 77257724
        self.assertFalse(ci.trusted(self.pr))
        self.pr["head"]["repo"]["id"] = 1491076015
        self.assertTrue(ci.trusted(self.pr))

    def test_unknown_source_reports_hold_without_setting_shared_commit_status(self):
        self.personal_source()
        self.pr["head"]["repo"]["id"] = 77
        with self.assertRaisesRegex(ValueError, "来源待核验"):
            ci.review_queue(self.event)
        comment, = [c.kwargs["body"] for c in self.api.call_args_list if c.args[0] == "issues/1/comments"]
        for term in ("来源待核验", "材料尚未审核", "无需重新提交", self.head):
            self.assertIn(term, comment)
        self.api.side_effect = lambda path, *args, **kwargs: (
            [dict(user=dict(login="github-actions[bot]"), body=comment)]
            if path.startswith("issues/1/comments?") else self.github(path, *args, **kwargs))
        ci.review({"number": 1, "sweep": True})
        self.assertEqual(sum(c.args[0] == "issues/1/comments" for c in self.api.call_args_list), 1)
        self.assertFalse(any(c.args[0].startswith(("statuses/", "pulls/1/files")) or c.args[0] == "graphql"
                             for c in self.api.call_args_list))
        self.snapshots.assert_not_called()
        self.assertIn("等待维护者", self.summary.read_text(encoding="utf8"))

    def test_personal_source_publishes_status_and_never_deletes_branch(self):
        self.personal_source()
        Path(os.environ["GITHUB_EVENT_PATH"]).write_text(json.dumps(self.event))
        files = fixture("migration", [])
        self.snapshots.side_effect = [{OP: files}, {OP: {}}, {OP: files}]
        ci.review_queue(self.event)
        self.assertEqual([c.kwargs["state"] for c in self.api.call_args_list if "state" in c.kwargs],
                         ["pending", "success"])
        merge, = [call for call in self.api.call_args_list if call.args[0] == "graphql"]
        self.assertEqual(merge.kwargs["variables"]["input"], {
            "pullRequestId": self.pr["node_id"], "expectedHeadOid": self.head,
            "mergeMethod": "SQUASH", "commitHeadline": f"ops({OP}): migration (#1)",
            "commitBody": "算子问题 v1 · AscendNPU-IR\n\n## 问题反馈\n- 暂无",
        })
        with patch.dict(os.environ, MERGE_SHA=self.merged):
            ci.publish()
        self.assertFalse(any("refs/heads/submit/example" in c.args for c in ci.git.call_args_list))
        self.assertFalse(any(c.args[0].endswith("/comments") for c in self.api.call_args_list))

    def test_fork_rejection_mentions_author_and_deduplicates_same_version(self):
        self.personal_source()
        self.snapshots.return_value = {OP: {}}
        with self.assertRaisesRegex(ValueError, "缺少 submission.json"):
            ci.review_queue(self.event)
        comments = [c.kwargs["body"] for c in self.api.call_args_list if c.args[0].endswith("/comments")]
        self.assertEqual(len(comments), 1)
        for term in ("@submitter", "缺少 submission.json", "修改建议", "当前 PR 的来源分支", self.head):
            self.assertIn(term, comments[0])
        self.api.reset_mock()
        self.api.side_effect = lambda path, *a, **kw: (
            [dict(user=dict(login="github-actions[bot]"), body=comments[0])]
            if path.startswith("issues/1/comments?") else self.github(path, *a, **kw))
        ci.fetch.side_effect = [self.head]
        with self.assertRaises(ValueError):
            ci.review_queue(self.event)
        self.assertFalse(any((c.args[0] == "graphql" or c.args[0].endswith("/comments")) for c in self.api.call_args_list))

    def test_fork_body_only_fix_recovers_on_sweep_and_freezes_feedback(self):
        self.personal_source()
        files = fixture("optimization", sample(76))
        self.snapshots.side_effect = [{OP: files}, {OP: {}}] * 2
        with self.assertRaisesRegex(ValueError, "S3"):
            ci.review(self.event)
        comment, = [c.kwargs["body"] for c in self.api.call_args_list if c.args[0] == "issues/1/comments"]
        for word in ("模板未填完整", "问题反馈", "直接编辑", "--pr", "待验证"):
            self.assertIn(word, comment)
        self.assertNotIn("推送到当前 PR", comment)
        self.api.side_effect = lambda path, *a, **kw: (
            [dict(user=dict(login="github-actions[bot]"), body=comment)]
            if path.startswith("issues/1/comments?") else self.github(path, *a, **kw))
        ci.review(dict(number=1, sweep=True))
        self.assertFalse(any(c.args[0] == "graphql" for c in self.api.call_args_list))
        self.pr["body"] = "## 问题反馈\n- 启动开销 | 待验证 | 算子级 | 短用例耗时偏高 | 分块未见改善 | 先对照空内核"
        ci.fetch.side_effect = [self.head, self.base]
        ci.review(dict(number=1, sweep=True))
        merged, = [c for c in self.api.call_args_list if c.args[0] == "graphql"]
        self.assertEqual(merged.kwargs["variables"]["input"]["commitBody"], "算子问题 v1 · AscendNPU-IR\n\n" + self.pr["body"])

    def test_backfill_rejected_even_after_s1_or_with_blocker(self):
        op = "DSADenseFwdOp"
        files = fixture("migration", [])
        meta = json.loads(files["submission.json"])
        meta.update(operator=op, status="blocked", blocker="历史峰值变化")
        files["submission.json"] = json.dumps(meta).encode()
        self.personal_source()
        self.snapshots.side_effect = [{op: files}, {op: files}]

        def reply(path, *a, **kw):
            if path.startswith("pulls/1/files"):
                return [dict(filename=f"operators/{op}/submission/submission.json", status="modified")]
            if path.startswith("compare/"):
                return dict(merge_base_commit=dict(sha=self.base))
            return self.github(path, *a, **kw)

        self.api.side_effect = reply
        with self.assertRaisesRegex(ValueError, "补交需要 S4"):
            ci.review_queue(self.event)
        calls = self.api.call_args_list
        self.assertFalse(any(c.args[0] == "graphql" for c in calls))
        self.assertEqual([c.kwargs["state"] for c in calls if "state" in c.kwargs], ["pending", "failure"])
        comments = [c.kwargs["body"] for c in calls if c.args[0].endswith("/comments")]
        self.assertEqual(len(comments), 1)
        for text in ("@submitter", "S4", "17 例", "MFU ≥ 50%", "environment.json", "results.jsonl", "维护者"):
            self.assertIn(text, comments[0])

    def test_sweep_refuses_lower_score_even_above_goal(self):
        self.snapshots.side_effect = [{OP: fixture("candidate", sample(90.5))},
                                      {OP: fixture("candidate", sample(91))}]
        self.api.side_effect = lambda path, *a, **kw: (
            dict(merge_base_commit=dict(sha=self.base)) if path.startswith("compare/")
            else self.github(path, *a, **kw))
        with self.assertRaisesRegex(ValueError, "回退"):
            ci.review({"number": 1, "sweep": True})
        self.assertFalse(any(c.args[0] == "graphql" for c in self.api.call_args_list))
        text = self.summary.read_text(encoding="utf8")
        for phrase in ("回退", "91.000000%", "90.500000%", f"submit.py {OP}"):
            self.assertIn(phrase, text)

    def test_existing_operator_changed_on_team_requires_update(self):
        self.personal_source()
        files = fixture("migration", [])
        self.snapshots.side_effect = [{OP: files}, {OP: files}]
        self.api.side_effect = lambda path, *a, **kw: (
            dict(merge_base_commit=dict(sha="d"*40)) if path.startswith("compare/") else self.github(path, *a, **kw))
        ci.git.side_effect = lambda cmd, *a, **kw: b"submission.json" if cmd == "diff" else self.base.encode()
        with self.assertRaisesRegex(ValueError, "基线已更新"):
            ci.review(self.event)
        self.assertFalse(any(c.args[0] == "graphql" for c in self.api.call_args_list))

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF="refs/heads/team")
    def test_dispatch_rechecks_current_pr_and_continues_after_rejection(self):
        self.personal_source()
        self.snapshots.side_effect = [{OP: fixture("migration", [])}, {OP: {}}]
        ci.review_queue({"inputs": {"pr_numbers": "1, 1"}})
        self.assertIn("已合入 team", self.summary.read_text(encoding="utf8"))
        with patch("ci.review", side_effect=[ValueError("invalid"), None]) as review:
            with self.assertRaisesRegex(ValueError, "PR.*10"):
                ci.review_queue({"inputs": {"pr_numbers": "10,11"}})
            self.assertEqual([c.args[0]["number"] for c in review.call_args_list], [10,11])
            with self.assertRaisesRegex(ValueError, "PR 编号"):
                ci.review_queue({"inputs": {"pr_numbers": "1,../other"}})
            self.assertEqual(review.call_count, 2)

    def test_newer_push_suppresses_old_failure_comment(self):
        self.snapshots.return_value = {OP: {}}
        self.event["pull_request"] = dict(self.pr)
        self.api.side_effect = [self.pr, [dict(filename=f"operators/{OP}/submission/x", status="added")],
                                {}, {}, dict(self.pr, head=dict(sha="f" * 40))]
        with self.assertRaisesRegex(ValueError, "缺少 submission.json"):
            ci.review(self.event)
        self.assertIn("缺少 submission.json", self.summary.read_text(encoding="utf8"))
        self.assertFalse(any(c.args[0].endswith("/comments") for c in self.api.call_args_list))

    @patch.dict(os.environ, GITHUB_EVENT_NAME="schedule", GITHUB_REF="refs/heads/team")
    def test_sweep_skips_drafts_and_merges_missed_personal_pr(self):
        self.personal_source()
        self.snapshots.side_effect = [{OP: fixture("migration", [])}, {OP: {}}]
        self.api.side_effect = lambda path, *a, **kw: (
            [dict(number=99, draft=True), dict(number=1, draft=False)] if path.startswith("pulls?")
            else self.github(path, *a, **kw))
        ci.review_queue({"schedule": "7,22,37,52 * * * *"})
        merge, = [call for call in self.api.call_args_list if call.args[0] == "graphql"]
        self.assertEqual(merge.kwargs["variables"]["input"], {
            "pullRequestId": self.pr["node_id"], "expectedHeadOid": self.head,
            "mergeMethod": "SQUASH", "commitHeadline": f"ops({OP}): migration (#1)",
            "commitBody": "算子问题 v1 · AscendNPU-IR\n\n## 问题反馈\n- 暂无",
        })
        self.assertFalse(any("pulls/99" in c.args[0] for c in self.api.call_args_list))
        self.assertEqual((self.summary.parent / "output").read_text().strip(), "batch_merged=yes")

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF="refs/heads/team")
    def test_update_scan_only_reviews_open_non_drafts_on_team(self):
        self.api.side_effect = [[dict(number=1, draft=True), dict(number=2, draft=False)]]
        event = {"inputs": {"pr_numbers": "scan"}}
        with patch("ci.review") as review:
            ci.review_queue(event)
            with patch.dict(os.environ, GITHUB_REF="refs/heads/main"):
                with self.assertRaisesRegex(ValueError, "只允许在 team"):
                    ci.review_queue(event)
            review.assert_called_once_with(dict(number=2, sweep=True))
        self.assertFalse((self.summary.parent / "output").exists())

    def test_wrong_base_branch_and_old_layout_remind_once(self):
        self.personal_source()
        self.pr["base"]["ref"] = "main"
        self.pr["head"]["ref"] = "feat/op-example"
        comments = []
        def reply(path, *a, **kw):
            if path.startswith("pulls/1/files"):
                return [dict(filename=f"03-算子交付/{OP}/kernel.py", status="added")]
            if path.startswith("issues/1/comments?"):
                return comments
            if path == "issues/1/comments":
                comments.append(dict(user=dict(login="github-actions[bot]"), body=kw["body"]))
            return self.github(path, *a, **kw)
        self.api.side_effect = reply
        ci.review(self.event)
        ci.review(dict(number=1, sweep=True))
        self.assertEqual(len(comments), 1)
        for word in ("@submitter", "提交方式需调整", "team", "submit/", "submission/", "修改建议", self.head):
            self.assertIn(word, comments[0]["body"])
        self.assertFalse(any(c.args[0].startswith("statuses/") for c in self.api.call_args_list))
        ci.fetch.assert_not_called()

    def test_sweep_ignores_maintenance_and_handled_failure(self):
        self.pr["head"]["ref"] = "fix/reference"
        self.api.side_effect = lambda path, *a, **kw: (
            [dict(filename="workloads/shared.py", status="modified")] if path.startswith("pulls/1/files")
            else self.github(path, *a, **kw))
        ci.review(dict(number=1, sweep=True))
        self.pr["head"]["ref"] = "submit/example"
        self.api.side_effect = lambda path, *a, **kw: (
            [dict(user=dict(login="github-actions[bot]"), body=f"审核未通过 {ci.WEB}/commit/{self.head}")]
            if path.startswith("issues/1/comments?") else self.github(path, *a, **kw))
        ci.review(dict(number=1, sweep=True))
        self.assertFalse(any(len(c.args)>1 for c in self.api.call_args_list))
        ci.fetch.assert_not_called()

    def test_malformed_branch_does_not_merge_correct_submission(self):
        self.pr["head"]["ref"] = "feature/example"
        ci.review(self.event)
        self.assertIn("来源分支", self.summary.read_text(encoding="utf8"))
        self.assertNotIn("提交范围不符", self.summary.read_text(encoding="utf8"))
        ci.fetch.assert_not_called()

    def test_failure_is_distinct_from_untested(self):
        rows = sample()[:1]
        rows[0].update(status="failed", reason="Verify", samples_ms=[])
        row, results, note = check(OP, fixture("correctness", rows))
        for text in (summary(row, results, note), ci.confirmation(row, results)):
            self.assertIn("运行失败 1 例", text)
            self.assertIn("待验证 4 例", text)
            self.assertNotIn("本轮未实测", text)
            self.assertNotIn("未提交实测结果", text)

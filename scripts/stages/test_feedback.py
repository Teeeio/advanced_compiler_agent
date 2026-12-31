"""Exercise review messages with synthetic submissions. No device or GitHub access."""
import hashlib
import json
import unittest

from check import check, seed_for
from feedback import rejection
from problems import HEADER, TEMPLATE_ROW, ProblemTemplateError, parse_problems
from test_check import OP, fixture, sample

SHA = "f" * 40


class FeedbackTest(unittest.TestCase):
    def reject(self, files):
        with self.assertRaises(ValueError) as error:
            check(OP, files)
        reply = rejection(OP, str(error.exception), SHA)
        for phrase in ("未合并", "位置", "修改建议", SHA, f"submit.py {OP}", "当前 PR 的来源分支"):
            self.assertIn(phrase, reply)
        for phrase in ("无法核验提交内容", "原 PR 分支", "若修改了源码", "提交规则"):
            self.assertNotIn(phrase, reply)
        return reply

    def test_scope_fix_matches_the_rejection(self):
        reply = rejection(None, "重命名需单独评审", SHA)
        self.assertIn("将重命名改动拆到单独的 PR", reply)
        self.assertNotIn("只保留", reply)
        empty = rejection(None, "没有发现提交文件", SHA)
        self.assertIn("operators/<算子名>/submission/", empty)
        self.assertNotIn("重命名", empty)

    def test_fork_scope_compares_with_team_not_personal_origin(self):
        for issue in ("提交文件必须位于单算子的 submission/ 目录内",
                      "仅允许单算子的 submission/ 目录，不可混入脚本、历史或其他算子"):
            reply = rejection(None, issue, SHA)
            for text in (issue, "operators/<算子名>/submission/", "当前 PR 的来源分支",
                         "git fetch https://github.com/Teeeio/advanced_compiler_agent.git team",
                         "git diff --name-status FETCH_HEAD...HEAD"):
                self.assertIn(text, reply)
            self.assertNotIn("origin/team", reply)

    def test_same_operator_advanced(self):
        issue = "同一算子的提交基线已更新，请先同步 team"
        reply = rejection(OP, issue, SHA)
        for text in (issue, "保留已合入的进展", "重新测量", "当前 PR 的来源分支",
                     f"HEAD..FETCH_HEAD -- operators/{OP}/submission/", f"submit.py {OP}"):
            self.assertIn(text, reply)
        self.assertNotIn("--seal", reply)

    def test_digest_fixes_distinguish_implementation_from_results(self):
        for path, hint in (("candidate/amax.py", "须重新测试"), ("results.jsonl", "确认与本次实测实现")):
            files = fixture("candidate", sample())
            files[path] += b"\n"
            reply = self.reject(files)
            self.assertIn(hint, reply)
            self.assertIn(f"check.py {OP} --seal", reply)

    def test_missing_evidence(self):
        for name, hint in (("experience.md", "局限与回退"), ("candidate/README.md", "加载方法"),
                           ("environment.json", "设备"), ("results.jsonl", "每行记录")):
            with self.subTest(file=name):
                files = fixture("candidate", sample())
                del files[name]
                reply = self.reject(files)
                self.assertIn(name, reply)
                self.assertIn(hint, reply)

    def test_case_and_action(self):
        rows = sample()
        cid = rows[0]["case_id"]
        for field, value, hint in (("seed", -1, str(seed_for(OP, cid))), ("mbu_pct", 1, "mbu_peak"),
                                   ("records", [], "samples_ms"), ("params", {}, "dtype"),
                                   ("status", "failed", "reason"), ("status", "unknown", "verified")):
            with self.subTest(field=field):
                broken = [dict(rows[0], **{field: value})] + rows[1:]
                reply = self.reject(fixture("candidate", broken))
                for expected in ("results.jsonl", f"--describe --case {cid}", hint):
                    self.assertIn(expected, reply)

    def test_incomplete_or_below_target(self):
        partial = self.reject(fixture("candidate", sample()[:-1]))
        self.assertIn("已测 4/5 例", partial)
        self.assertIn("S3", partial)
        self.assertNotIn("实测未达标", partial)
        reply = self.reject(fixture("candidate", sample(78)))
        for phrase in ("实测未达标", "平均 MBU 78.000%", "目标 90%", "optimization"):
            self.assertIn(phrase, reply)
        self.assertNotIn("模板未填完整", reply)

    def test_body_template_and_missing_section(self):
        for body, reason in ((f"{HEADER}\n{TEMPLATE_ROW}", "仍有模板占位"),
                             ("## 本轮进度\n完成正确性测试", "PR 正文缺少独立的二级标题")):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ProblemTemplateError, reason) as error:
                    parse_problems(body, ())
                reply = rejection(OP, error.exception, SHA)
                for phrase in ("模板未填完整", reason, "直接编辑", f"submit.py {OP} --pr"):
                    self.assertIn(phrase, reply)
                self.assertNotIn("实测未达标", reply)

    def test_file_field_or_line(self):
        for name, raw, issue in (("submission.json", b"{}", "缺少必填字段 stage"),
                                 ("environment.json", b"{\n?", "第 2 行第 1 列的 JSON 格式错误"),
                                 ("experience.md", b"\xff", "必须使用 UTF-8 编码")):
            with self.subTest(file=name):
                files = fixture("candidate", sample())
                files[name] = raw
                self.assertIn(f"{name} {issue}", self.reject(files))
        rows = sample()
        del rows[1]["correctness"]["total_outputs"]
        self.assertIn("results.jsonl 第 2 行 缺少必填字段 total_outputs", self.reject(fixture("candidate", rows)))

    def test_malformed_results(self):
        for raw, issue in ((b"[]", "行 必须是 JSON 对象"), (b"{", "行第 2 列的 JSON 格式错误"),
                           (b'{"op":"bad","case_id":"@x"}', "行的 op 或 case_id 不在清单内")):
            with self.subTest(issue=issue):
                files = fixture("candidate", sample()[:1])
                files["results.jsonl"] += b"\n" + raw
                meta = json.loads(files["submission.json"])
                meta["results_sha256"] = hashlib.sha256(files["results.jsonl"]).hexdigest()
                files["submission.json"] = json.dumps(meta).encode()
                reply = self.reject(files)
                self.assertIn("results.jsonl 第 2 " + issue, reply)
                self.assertNotIn("@x", reply)

    def test_no_submission_text_echo(self):
        payload = "@other [x](https://example.org)\n::error::bad"
        for op, issue in ((None, payload), (payload, "缺少 submission.json"), (OP, payload),
                          (OP, "S4 缺少 experience.md" + payload), (OP, "long-seq-bfloat16 " + payload)):
            reply = rejection(op, issue, payload)
            for marker in ("@other", "example.org", "::error::"):
                self.assertNotIn(marker, reply)
        self.assertIn("git diff", rejection(None, "重命名需单独评审", SHA))
        self.assertNotIn("private_id", rejection(OP, "private_id 输入种子不符", SHA))
        self.assertNotIn("private_key", rejection(OP, "submission.json 缺少必填字段 private_key", SHA))

"""Exercise the PR feedback contract without a device, git remote or token."""
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from check import CASES, HERE, check
from problems import ProblemError, parse_problems, review_problems, snapshot
from test_check import OP, development_fixture, fixture, sample

CASES_OP = CASES[OP]
NONE = "## 问题反馈\n- 暂无"
ONE = ("## 问题反馈\n- 启动开销 | 已复现 | long-seq-bfloat16 | 全量平均只有 76% | "
       "调整分块未改善 | 对比空内核耗时")


class ProblemTest(unittest.TestCase):
    def test_required_by_stage_or_status(self):
        failed = sample()[:1]
        failed[0].update(status="failed", reason="Verify", samples_ms=[])
        for stage, rows, required in (("migration", [], False), ("candidate", sample(), False),
                                      ("correctness", failed, True), ("optimization", sample(76), True),
                                      ("optimization", sample()[:1], True)):
            with self.subTest(stage=stage, count=len(rows)):
                row, results, _ = check(OP, fixture(stage, rows))
                if not required:
                    self.assertEqual(review_problems(NONE, row, results, CASES_OP), [])
                    row.update(status="blocked", blocker="等待空闲设备")
                with self.assertRaises(ProblemError):
                    review_problems(NONE, row, results, CASES_OP)
                self.assertEqual(len(review_problems(ONE, row, results, CASES_OP)), 1)

    def test_visible_entries_survive_squash(self):
        body = ("## 本轮进度\n<!-- 模板 -->\n" + ONE +
                "\n- 环境 | 待验证 | 算子级 | 缺少独占卡位 | 尚未锁频复测 | 申请独占窗口\n"
                "## 证据与自检\n- [x] 已检查")
        issues = parse_problems(body.replace("\n", "\r\n"), CASES_OP)
        self.assertEqual([p[:3] for p in issues], [
            ["启动开销", "已复现", "long-seq-bfloat16"], ["环境", "待验证", "算子级"]])
        for items in (issues, []):
            self.assertEqual(parse_problems(snapshot("OpenTileIR", items), CASES_OP), items)

    def test_reject_hidden_incomplete_and_duplicate_entries(self):
        for body in (None, "<!--\n" + ONE + "\n-->", "```md\n" + ONE + "\n```",
                     "<!--\n" + ONE, "    " + ONE.replace("\n", "\n    "),
                     ONE + "\n" + NONE, ONE + "\n" + ONE.splitlines()[1],
                     ONE.replace("long-seq-bfloat16", "invented-case"),
                     ONE.replace("启动开销", "主题"), ONE.replace("已复现", "已解决"),
                     ONE.replace("对比空内核耗时", "所需支持或下一步"),
                     ONE.replace("调整分块未改善", "参考 https://example.org"), ONE.rsplit("|", 1)[0]):
            with self.subTest(body=body), self.assertRaises(ProblemError):
                parse_problems(body, CASES_OP)

    def test_check_cli_uses_the_actual_body(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "operators" / OP / "submission"
            (dest / "candidate").mkdir(parents=True)
            for path, data in development_fixture(OP, stage="optimization", score=76).items():
                (dest / path).write_bytes(data)
            body = Path(tmp) / "PR.md"
            cmd = [sys.executable, "-X", "utf8", "-B", str(HERE / "check.py"), OP, "--pr-body", str(body)]
            body.write_text(NONE, encoding="utf8")
            result = subprocess.run(cmd, cwd=tmp, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("S3", result.stderr.decode())
            folder = Path(tmp) / "reports/local" / OP
            self.assertFalse(folder.exists())
            body.write_text(ONE, encoding="utf8")
            subprocess.run(cmd, cwd=tmp, check=True, capture_output=True)
            self.assertIn("76.000%", (folder / "overview.svg").read_text("utf8"))
            self.assertIn("overview.svg", (folder / "report.md").read_text("utf8"))

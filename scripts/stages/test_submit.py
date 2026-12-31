import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import submit


class SubmitTest(unittest.TestCase):
    def test_draft_preserves_edited_body(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "submission.json").write_text(json.dumps({"summary": "本轮改动", "next": "下轮复测"}),
                                                   encoding="utf-8")
            self.assertIn(submit.PROBLEM_DRAFT.encode(), submit.prepare_body(root, root, None))
            body = "## 问题反馈\n\n- 暂无\n".encode()
            (root / "pr.md").write_bytes(body)
            self.assertEqual(submit.prepare_body(root, root, {"body": "线上旧正文"}), body)

    def test_publishes_checked_body_to_original_pr_only_at_matching_head(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "submission"
            folder.mkdir()
            file = folder / "evidence.json"
            file.write_bytes(b"{}\n")
            pr = dict(body="旧正文", state="open", base={"ref": "team"},
                      head={"sha": "head", "ref": "submit/TestOp-test"}, html_url="mock-pr")
            args = SimpleNamespace(pr=157)
            body = "## 问题反馈\n\n- 暂无\n"
            path = file.as_posix().encode()

            def git(*cmd):
                if cmd[0] == "diff":
                    return b"" if "--find-renames" in cmd else path + b"\0"
                return {"rev-parse": b"head\n", "status": b"", "cat-file": b"{}\n", "ls-remote": b"base\n",
                        "ls-tree": b"100644 blob oid\t" + path + b"\0"}[cmd[0]]

            with patch.object(submit, "git", side_effect=git), patch.object(submit, "github", return_value=pr) as api:
                submit.publish(args, {}, folder, "base", "base", body, pr)
                api.assert_called_with(f"repos/{submit.REPO}/pulls/157", method="PATCH", payload={"body": body})
                api.reset_mock()
                pr["head"]["sha"] = "other"
                with self.assertRaisesRegex(ValueError, "本地 HEAD"):
                    submit.publish(args, {}, folder, "base", "base", body, pr)
                api.assert_called_once_with(f"repos/{submit.REPO}/pulls/157")

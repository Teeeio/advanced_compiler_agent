"""Exercise the member-facing commands without a device or an existing checkout."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from check import CASES, HERE, check, seed_for
from test_check import fixture, sample


class ExampleTest(unittest.TestCase):
    def test_init_and_templates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            op = "AddFwdOp"
            dest = root / "operators" / op / "submission"
            dest.parent.mkdir(parents=True)
            cli = [sys.executable, "-B", str(HERE / "check.py"), op]
            init = cli + ["--init", "--owner", "demo", "--route", "AscendNPU-IR"]
            subprocess.run(init, cwd=tmp, check=True, capture_output=True)
            self.assertEqual(sorted(p.name for p in dest.iterdir()), ["candidate", "submission.json"])
            meta = json.loads((dest / "submission.json").read_bytes())
            self.assertEqual((meta["stage"], meta["route"]), ("migration", "AscendNPU-IR"))
            draft = root / "reports/local" / op
            self.assertIn("【待填】", (draft / "candidate/README.md").read_text("utf8"))
            self.assertFalse(json.loads((draft / "environment.json").read_bytes())["selected"])
            rows = [json.loads(s) for s in (draft / "results.jsonl").read_bytes().splitlines()]
            self.assertEqual([r["case_id"] for r in rows], list(CASES[op]))
            for row in rows:
                cid = row["case_id"]
                self.assertEqual(row["params"], CASES[op][cid]["params"])
                self.assertEqual(row["seed"], seed_for(op, cid))
                self.assertEqual((row["status"], row["samples_ms"]), ("unmeasured", []))
            (draft / "experience.md").write_text("local notes", encoding="utf8")
            self.assertNotEqual(subprocess.run(init, cwd=tmp, capture_output=True).returncode, 0)
            subprocess.run(cli + ["--templates"], cwd=tmp, check=True, capture_output=True)
            self.assertEqual((draft / "experience.md").read_bytes(), b"local notes")

    def test_preview_and_unfinished_drafts(self):
        files = fixture("optimization", sample(76)[:1])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "operators/AmaxFwdOp/submission"
            (dest / "candidate").mkdir(parents=True)
            for path, blob in files.items():
                (dest / path).write_bytes(blob)
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE / "check.py"),
                                     "AmaxFwdOp", "--preview", "--historical"], cwd=tmp, check=True, capture_output=True)
            text = result.stdout.decode()
            self.assertIn("本地预览", text)
            self.assertIn("当前证据不足以计算全量成绩", text)
            self.assertNotIn("github.com", text)
            local = Path(tmp) / "reports/local/AmaxFwdOp"
            self.assertEqual((local / "report.md").read_text("utf8"), text.replace("\r\n", "\n"))
            self.assertIn("overview.svg", text)
            self.assertIn("待补齐", (local / "overview.svg").read_text("utf8"))
            self.assertEqual({p.relative_to(dest).as_posix(): p.read_bytes()
                              for p in dest.rglob("*") if p.is_file()}, files)
        for name in ("experience.md", "candidate/README.md"):
            with self.assertRaisesRegex(ValueError, "模板占位符"):
                check("AmaxFwdOp", {**files, name: (HERE / "templates" / name).read_bytes()})

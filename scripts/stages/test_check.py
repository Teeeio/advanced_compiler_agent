"""Run python -B -m unittest discover -s scripts/stages. No device or token required."""
import hashlib
import json
import unittest

from check import CASES, PEAKS, check
from ci import confirmation, rejection, scope
from report import operator_report

OP = "AmaxFwdOp"
ENTRY = "candidate/amax.py"


def sample(score=91):
    # Synthetic timing windows exercise the rules in isolation.
    rows = []
    for cid, c in CASES[OP].items():
        ms = c["declared_bytes"] * 1e5 / (score * PEAKS["mbu"])
        seed = int.from_bytes(hashlib.sha256(f"{OP}::{cid}".encode()).digest()[:4], "little")
        rows.append(dict(c, op=OP, seed=seed, case_id=cid, status="measured",
                         correctness=dict(checked_outputs=1, total_outputs=1, unchecked_reason=None, max_abs_err=0),
                         backend="example", latency_ms=ms, samples_ms=[ms]*15, records=[dict(latency_ms=ms)]*15,
                         mbu_pct=score, mfu_pct=c["flops"] * 1e5 / ms / PEAKS["mfu"]))
    return rows


def fixture(stage, rows):
    data = b"\n".join(json.dumps(r).encode() for r in rows)
    meta = dict(stage=stage, operator=OP, status="active", owner="fixture", route="AscendNPU-IR",
                summary="test", next="test", blocker="", candidate_sha256=hashlib.sha256(b"test").hexdigest(),
                results_sha256=hashlib.sha256(data).hexdigest())
    files = {"submission.json": json.dumps(meta).encode(), ENTRY:b"test"}
    if rows:
        env = dict(device="Ascend950PR_9579", protocol="test", source_sha256="a"*64, tilelang="0.1.15",
                   selected=[[OP, r["case_id"]] for r in rows], metric="mean_device_busy_union_ms",
                   warmup=3, repeats=15, flush_bytes=1<<30, torch="2.13.0+cpu", torch_npu="2.13.0.rc1",
                   mbu_peak=PEAKS["mbu"], mfu_peak=PEAKS["mfu"], python="3.12.9 (test)",
                   cann=dict.fromkeys(["CANN","COMPILER","TOOLKIT","OPP","RUNTIME","DRIVER"],"9.2.0"))
        files.update({"environment.json": json.dumps(env).encode(), "results.jsonl":data})
    if stage == "candidate":
        files["candidate/README.md"] = b"test"
        files["experience.md"] = "\n".join(f"# {t}\nlong-seq-bfloat16"
            for t in ("优化原理","实测结果","局限与回退","下一步")).encode()
    return files


class StageTest(unittest.TestCase):
    def test_receipts(self):
        version = "b" * 40
        for issue in ("S4 缺少 experience.md", "缺少实测环境 environment.json"):
            text = rejection(OP, issue, version)
            self.assertIn(issue, text)
            self.assertIn("未合并", text)
            self.assertIn("check.py AmaxFwdOp", text)
        row, results, _ = check(OP, fixture("optimization", sample(76)))
        text = confirmation(row, results, version)
        for phrase in ("S3", "76.000%", "还差 14.000", "未进行服务器复验", version):
            self.assertIn(phrase, text)
        row, results, _ = check(OP, fixture("optimization", sample(91)[:1]))
        self.assertIn("不足以计算全量", confirmation(row, results, version))

    def test_early(self):
        self.assertIsNone(check(OP,fixture("migration",[]))[0]["score"])
        early = sample()[:1]
        early[0]["status"] = "verified"
        self.assertEqual(check(OP,fixture("correctness",early))[0]["tested"],0)
        row, results, _ = check(OP, fixture("optimization",sample()[:2]))
        self.assertIsNone(row["score"])
        report = operator_report(dict(row, commit="a"*40, updated="2026-12-25",best=None),CASES[OP],results,"")
        self.assertIn("未提交",report)
        self.assertIn("尚未形成经验",report)

    def test_full(self):
        self.assertAlmostEqual(check(OP,fixture("candidate",sample(90)))[0]["score"],90)
        for stage, rows in (("candidate",sample(89)), ("candidate",sample()[:-1]), ("accepted",sample())):
            with self.assertRaises(ValueError):
                check(OP,fixture(stage,rows))
        f = fixture("candidate",sample())
        del f["experience.md"]
        with self.assertRaisesRegex(ValueError,"experience.md"):
            check(OP,f)

    def test_mismatches(self):
        for key, bad in [("mbu_pct",100),("samples_ms",[1]),("case_id","other"),("declared_bytes",0),
                         ("seed",0),("params",{}),("latency_ms",1)]:
            rows = sample()
            rows[0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(OP,fixture("candidate",rows))
        rows = sample()
        with self.assertRaises(ValueError):
            check(OP,fixture("optimization",rows+[rows[0]]))
        f = fixture("candidate",sample())
        f[ENTRY] = b"modified"
        with self.assertRaises(ValueError):
            check(OP,f)

    def test_scope(self):
        good = dict(filename="operators/AmaxFwdOp/submission/submission.json",status="added")
        self.assertEqual(scope([good]),OP)
        for path in (".github/workflows/test.yml","operators/FusedMoEFwdOp/submission/results.jsonl",
                     "operators/AmaxFwdOp/MANIFEST.yaml"):
            with self.assertRaises(ValueError):
                scope([good,dict(filename=path,status="modified")])

"""Exercise the official runner file format with synthetic, offline records."""
import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from development_profiles import PROFILES
from check import PEAKS
from import_run import CASES, convert, main

OP = "AmaxFwdOp"
CID = next(iter(CASES[OP]))
DIGEST = "a" * 64


class ImportTest(unittest.TestCase):
    def setUp(self):
        alternate = {op: row for op, row in PROFILES.items() if op not in (OP, "FusedMoESharedExpertFwdOp")}
        self.enterContext(patch.dict(PROFILES, alternate, clear=True))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.env = dict(ops=[OP], verify_only=False, python="3.12.9 (test)", torch="2.13.0+cpu",
                        device="Ascend950PR_9579", tilelang="0.1.15", torch_npu="2.13.0.rc1",
                        cann_components=dict.fromkeys("CANN RUNTIME COMPILER TOOLKIT OPP DRIVER".split(), "9.2.0"),
                        reservation="secret", clock_policy={"command": "/secret"})
        self.summary = dict(status="passed", passed=1, failed=0, source_changed=False, verify_only=False)
        self.receipt = dict(status="passed", guard_exit_code=0, result=self.summary, command=["/secret"])
        self.measure = dict(protocol="ascend950-profiler-locked-v1", metric="mean_device_busy_union_ms",
                            warmup=3, repeats=15, flush_bytes=1 << 30, latency_ms=1.0, samples_ms=[1.0]*15,
                            records=[dict(latency_ms=1.0, trace="/secret") for _ in range(15)])
        self.impl = dict(measurement=self.measure, correctness=dict(
            checked_outputs=1, total_outputs=1, max_abs_err=.0625, unchecked_reason=None))
        self.row = dict(op=OP, case_id=CID, params=CASES[OP][CID]["params"], status="measured",
                        seed=int.from_bytes(hashlib.sha256(f"{OP}::{CID}".encode()).digest()[:4], "little"),
                        implementations={"tileops": self.impl, "reference": {"debug": "secret"}})

    def write_run(self):
        for name, value in (("sources.json", {"file": "secret"}), ("environment.json", self.env),
                            ("receipt.json", self.receipt), ("results.jsonl", self.row)):
            (self.run_dir / name).write_text(json.dumps(value) + "\n", encoding="utf8")

    def test_measurement(self):
        self.write_run()
        env, rows = convert(OP, self.run_dir, "tileops", DIGEST)
        self.assertNotIn("secret", json.dumps([env, rows]))
        self.assertEqual(env["artifact_sha256"], DIGEST)
        self.assertEqual(rows[0]["backend"], "tileops")
        self.assertAlmostEqual(rows[0]["mbu_pct"], CASES[OP][CID]["declared_bytes"] * 1e5 / PEAKS["mbu"])
        with patch.dict(CASES[OP][CID], {"flops": None}):
            _, rows = convert(OP, self.run_dir, "tileops", DIGEST)
            self.assertIsNone(rows[0]["flops"])
            self.assertIsNone(rows[0]["mfu_pct"])
            self.assertEqual(len(rows[0]["samples_ms"]), 15)

    def test_pinned_protocol_import_only_accepts_matching_measurements(self):
        protocol = {k: self.measure[k] for k in ("metric", "warmup", "repeats", "flush_bytes")}
        protocol["case_reduce"] = "mean"
        peaks = dict(PEAKS, mbu=1.5e12)
        profile = dict(id="compat-profile", protocol=protocol, cases=CASES[OP], seed=None, peaks=peaks)
        self.write_run()
        with patch.dict(PROFILES, {OP: profile}):
            env, rows = convert(OP, self.run_dir, "tileops", DIGEST)
            self.assertEqual(env["case_set"], "compat-profile")
            self.assertAlmostEqual(rows[0]["mbu_pct"], CASES[OP][CID]["declared_bytes"] * 1e5 / peaks["mbu"])
            protocol["case_reduce"] = "median"
            with self.assertRaisesRegex(ValueError, "计时协议不同"):
                convert(OP, self.run_dir, "tileops", DIGEST)
            self.summary["verify_only"] = self.env["verify_only"] = True
            self.row["status"] = "verified"
            self.impl.pop("measurement")
            self.write_run()
            env, rows = convert(OP, self.run_dir, "tileops", DIGEST)
            self.assertEqual(env["case_set"], "compat-profile")
            self.assertEqual(rows[0]["status"], "verified")
            self.assertNotIn("latency_ms", rows[0])

    def test_no_substitution(self):
        for values, key, bad in ((self.impl, "status", "failed"), (self.measure, "samples_ms", [1.0]),
                                 (self.measure, "bytes", -1), (self.summary, "passed", 2),
                                 (self.impl["correctness"], "total_outputs", 2)):
            with self.subTest(field=key), patch.dict(values, {key: bad}):
                self.write_run()
                with self.assertRaises(ValueError):
                    convert(OP, self.run_dir, "tileops", DIGEST)
        self.write_run()
        for tag in ("absent", "reference"):
            with self.assertRaises(ValueError):
                convert(OP, self.run_dir, tag, DIGEST)

    def test_registered_name_seed(self):
        op, alias = "DSADenseFwdOp", "DSADecodeWithKVCacheFwdOp"
        cid, case = next(iter(CASES[op].items()))
        self.env["ops"] = [alias]
        self.row.update(op=alias, case_id=cid, params=case["params"],
                        seed=int.from_bytes(hashlib.sha256(f"{alias}::{cid}".encode()).digest()[:4], "little"))
        width = len(case["outputs"])
        self.impl["correctness"].update(checked_outputs=width, total_outputs=width)
        self.write_run()
        env, rows = convert(op, self.run_dir, "tileops", DIGEST)
        self.assertEqual(env["runner_op"], alias)
        self.assertEqual(rows[0]["op"], op)
        self.assertEqual(rows[0]["seed"], self.row["seed"])

    def test_dynamic_bytes_need_observed_count(self):
        op = "FusedMoESharedExpertFwdOp"
        cid, case = next(iter(CASES[op].items()))
        self.env["ops"] = [op]
        self.row.update(op=op, case_id=cid, params=case["params"],
                        seed=int.from_bytes(hashlib.sha256(f"{op}::{cid}".encode()).digest()[:4], "little"))
        self.impl["correctness"].update(checked_outputs=2, total_outputs=2)
        self.write_run()
        with self.assertRaisesRegex(ValueError, "active_experts"):
            convert(op, self.run_dir, "tileops", DIGEST)
        count = case["params"]["top_k"]
        self.measure["roofline_data_terms"] = {"active_experts": count}
        self.write_run()
        _, rows = convert(op, self.run_dir, "tileops", DIGEST)
        self.assertEqual(rows[0]["declared_bytes"], case["fixed_bytes"] + count * case["bytes_per_expert"])

    def test_guard_failure(self):
        self.receipt.update(status="failed", guard_exit_code=76)
        self.write_run()
        _, rows = convert(OP, self.run_dir, "tileops", DIGEST)
        self.assertEqual(rows[0]["status"], "unmeasured")
        self.assertNotIn("samples_ms", rows[0])
        self.row.update(status="failed", error="Traceback /secret")
        self.summary.update(status="failed", failed=1, passed=0)
        self.write_run()
        _, rows = convert(OP, self.run_dir, "tileops", DIGEST)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertNotIn("secret", json.dumps(rows))

    def test_cli_verify_only(self):
        self.summary["verify_only"] = self.env["verify_only"] = True
        self.row["status"] = "verified"
        self.impl.pop("measurement")
        self.write_run()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.run_dir)
        folder = Path("operators") / OP
        folder.mkdir(parents=True)
        (folder / "MANIFEST.yaml").touch()
        args = [OP, str(self.run_dir), "--tag", "tileops", "--artifact-sha256", DIGEST]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            main(args)
            with self.assertRaises(SystemExit):
                main(args)
            main(args + ["--replace"])
        row = json.loads((folder / "submission/results.jsonl").read_bytes())
        self.assertEqual(row["status"], "verified")
        self.assertNotIn("latency_ms", row)

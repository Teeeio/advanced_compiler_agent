"""只用临时目录中的合成诊断回执测试，禁止写入真实台账。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from study import diagnostics_report as report


class TestDiagnosticsReport(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fft, self.fla = self.root / "fft.csv", self.root / "fla.csv"
        self.index = self.root / "diagnostics.json"
        self.public = self.root / "public"
        self.public.mkdir()
        for key, value in (("PUBLIC", self.public), ("INDEX", self.index)):
            location = patch.object(report, key, value)
            location.start()
            self.addCleanup(location.stop)
        self.data = {}
        with (self.public / "cases.csv").open("w", encoding="utf-8", newline="") as f:
            ledger = csv.writer(f)
            ledger.writerow(["算子", "用例"])
            for kind, modules in report.MODULES.items():
                rows = self.data[kind] = []
                impls = ("torch_stockham", "torch_stockham_addcmul") if kind == "FFT" else ("fla",)
                for mod in modules:
                    for case in mod.CASES:
                        ledger.writerow([mod.OP, case])
                        for seed in ("75", "193"):
                            for impl in impls:
                                rows.append(dict(op=mod.OP, case=case, seed=seed, implementation=impl,
                                                 status="matched", stage="compare", error="", max_output="2e-10",
                                                 max_state="0.0" if kind == "FLA" else ""))
                                if kind == "FLA":
                                    rows[-1]["tensor_sha256"] = f"{len(rows):064x}"
        self.assertEqual([len(rows) for rows in self.data.values()], [8, 60])

    def write(self, kind, rows, fields=None):
        path = self.fft if kind == "FFT" else self.fla
        fields = fields or (report.HASH_FIELDS if kind == "FLA" else report.FIELDS)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_all_receipts_and_partial_match(self):
        fft, fla = self.data["FFT"], self.data["FLA"]
        fft[0].update(status="mismatch", error="AssertionError", max_output="1.0")
        for row in fla[:2]:
            row.update(status="error", stage="compute", error="PrivateKernelFailure", max_output="", max_state="")
        for row in fla[2:4]:
            row.update(status="mismatch", error="AssertionError", max_state="1.0")
        fla[4].update(status="error", stage="return", error="RuntimeError", max_output="", max_state="")
        for row in fla[:5]:
            row["tensor_sha256"] = ""
        self.write("FFT", reversed(fft))
        self.write("FLA", reversed(fla))
        report.main(self.fft, self.fla)
        index = json.loads(self.index.read_bytes())
        self.assertEqual(sum(map(len, index.values())), 32)
        for row, kind, status, matched, total in (
            (fft[0], "FFT", "incomplete", 3, 4), (fft[4], "FFT", "matched", 4, 4),
            (fla[0], "FLA", "error", 0, 2), (fla[2], "FLA", "mismatch", 0, 2),
            (fla[4], "FLA", "incomplete", 1, 2), (fla[6], "FLA", "matched", 2, 2),
        ):
            self.assertEqual(index[row["op"]][row["case"]],
                             dict(kind=kind, status=status, matched=matched, total=total))
        for kind, size in (("fft", 8), ("fla", 60)):
            path = self.public / f"diagnostics-{kind}.csv"
            with path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), size)
            self.assertEqual(list(rows[0]), report.HASH_FIELDS if kind == "fla" else report.FIELDS)
            self.assertNotIn("PrivateKernelFailure", path.read_text("utf-8"))
        self.assertIn("OtherError", {r["error"] for r in rows})
        self.assertEqual({r["tensor_sha256"] for r in rows}, {r["tensor_sha256"] for r in fla})
        self.assertEqual(set(self.root.iterdir()), {self.public, self.index, self.fft, self.fla})

    def test_explicit_zero_only_for_the_failed_oracles(self):
        rows = self.data["FLA"]
        retry = []
        for r in rows:
            if r["op"] == report.delta_fla.OP:
                cfg = report.delta_fla.CASES[r["case"]]
                if not cfg["initial"] and cfg["shape"][1] != 1:
                    retry.append(dict(r, implementation="fla_zero"))
        self.assertEqual(len(retry), 16)
        self.write("FFT", self.data["FFT"])
        self.write("FLA", retry)
        zero = self.fla.rename(self.root / "zero.csv")
        self.write("FLA", rows)
        with self.assertRaisesRegex(ValueError, "compilation failures"):
            report.main(self.fft, self.fla, zero)
        for row in rows:
            if dict(row, implementation="fla_zero") in retry:
                row.update(status="error", stage="compute", error="MLIRCompilationError",
                           tensor_sha256="", max_output="", max_state="")
        self.write("FLA", rows)
        report.main(self.fft, self.fla, zero)
        self.assertIn("MLIRCompilationError", (self.public / "diagnostics-fla.csv").read_text())
        self.assertIn("fla_zero", (self.public / "diagnostics-fla-zero.csv").read_text())
        record = json.loads(self.index.read_bytes())[retry[0]["op"]][retry[0]["case"]]
        self.assertEqual(record, dict(kind="FLA 零初态", status="matched", matched=2, total=2))

    def test_reject_unknown_and_unverified_rows(self):
        for kind in ("FFT", "FLA"):
            rows = self.data[kind]
            for changes in (
                dict(seed="76"), dict(op="UnknownOp"), dict(case="short-alias"), dict(implementation="other"),
                dict(status="incomplete"), dict(stage="transfer"), dict(error="RuntimeError"),
                dict(max_output=""), dict(max_output="nan"), dict(max_output="1e309"), dict(max_output="-1"),
                dict(max_state="" if kind == "FLA" else "0"), dict(status="mismatch", error="RuntimeError"),
                dict(status="error", stage="compute", error="RuntimeError"),
                dict(status="error", stage="compute", error="user/private/path", max_output="", max_state=""),
                dict(status="error", stage="unknown", error="RuntimeError", max_output="", max_state=""),
            ):
                with self.subTest(kind=kind, changes=changes), self.assertRaises(ValueError):
                    if kind == "FLA" and changes.get("status") in ("error", "mismatch"):
                        changes["tensor_sha256"] = ""
                    self.write(kind, [dict(rows[0], **changes), *rows[1:]])
                    report.reconcile(kind, self.fft if kind == "FFT" else self.fla)

    def test_tensor_digests_and_legacy_fft(self):
        rows = self.data["FLA"]
        for changes in (dict(tensor_sha256=""), dict(tensor_sha256="g" * 64),
                        dict(tensor_sha256="a" * 63), dict(status="mismatch", error="AssertionError")):
            self.write("FLA", [dict(rows[0], **changes), *rows[1:]])
            with self.assertRaises(ValueError):
                report.reconcile("FLA", self.fla)
        self.write("FFT", self.data["FFT"], report.HASH_FIELDS)
        public, _ = report.reconcile("FFT", self.fft)
        self.assertTrue(all(r["tensor_sha256"] == "" for r in public))

    def test_missing_duplicate_or_extra_fields_never_publish(self):
        self.write("FFT", self.data["FFT"])
        rows = self.data["FLA"]
        for bad in (rows[:-1], rows[:4], rows[:-1] + rows[:1]):
            self.write("FLA", bad)
            with self.assertRaises(ValueError):
                report.main(self.fft, self.fla)
        self.write("FLA", rows, [*report.HASH_FIELDS, "hostname"])
        with self.assertRaises(ValueError):
            report.main(self.fft, self.fla)
        self.write("FLA", rows)
        with (self.public / "cases.csv").open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([rows[0]["op"], rows[0]["case"]])
        with self.assertRaises(ValueError):
            report.main(self.fft, self.fla)
        self.assertFalse(self.index.exists())
        self.assertEqual([x.name for x in self.public.iterdir()], ["cases.csv"])

"""核对逐例清单生成，不写入公开报告或真实台账。"""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from study import inventory


class InventoryTest(unittest.TestCase):
    def test_static_coverage_and_distinct_cases(self):
        generated = inventory.render()
        markdown = generated[inventory.REPORT]
        matrix = generated[inventory.REPORT.with_name("cases.csv")]
        rows = list(csv.DictReader(io.StringIO(matrix.lstrip("\ufeff"))))
        self.assertEqual(len(rows), 804)
        original = {(row["算子"], row["用例"]) for row in rows if not row["重复记录原始ID"]}
        aliases = [row for row in rows if row["重复记录原始ID"]]
        self.assertEqual(len(aliases), 14)
        self.assertEqual(len(original), 790)
        for row in aliases:
            self.assertEqual(row["910复验状态"], "重复记录")
            self.assertIn((row["重复记录实际算子"], row["重复记录对应用例"]), original)
        modules = inventory.control.PROFILE | inventory.control.EXTRA
        covered = set()
        for name in modules:
            mod = inventory.import_module("study." + name)
            bindings = {(mod.OP, case) for case in mod.CASES}
            self.assertFalse(bindings - original, name)
            covered.update(bindings)
        self.assertEqual(original, covered)
        self.assertIn(f"{len(modules)} 个登记模块", markdown)
        self.assertIn("790/790 个用例", markdown)
        self.assertIn("清单中缺少脚本的用例 0 个", markdown)
        self.assertNotIn("未覆盖 7 例", markdown)

    def test_diagnostic_columns_preserve_existing_evidence(self):
        data = json.loads((inventory.LEDGER / "base.json").read_bytes())
        for name in ("extra-team", "extra-cases"):
            data["byOp"].update(json.loads((inventory.LEDGER / f"{name}.json").read_bytes()))
        aliases = inventory.engram_aliases(data)
        reference = (inventory.LEDGER / "reference.json").read_bytes()
        examples = {
            "GLAFwdOp": {
                "decode-b1-d64-bfloat16": dict(kind="FLA", status="matched", matched=2, total=2),
                "prefill-2k-bfloat16": dict(kind="FLA", status="error", matched=0, total=2),
            },
            "FFTC2CFwdOp": {
                "throughput-4k-complex128": dict(kind="FFT", status="incomplete", matched=1, total=4),
                "scientific-1m-complex128": dict(kind="FFT", status="mismatch", matched=0, total=4),
            },
        }
        with TemporaryDirectory() as tmp, patch.object(inventory, "LEDGER", Path(tmp)):
            (inventory.LEDGER / "reference.json").write_bytes(reference)
            index = inventory.LEDGER / "diagnostics.json"
            index.write_text("{}", encoding="utf8")
            empty = list(csv.reader(io.StringIO(inventory.case_matrix(data, aliases))))
            index.write_text(json.dumps(examples), encoding="utf8")
            with_results = list(csv.reader(io.StringIO(inventory.case_matrix(data, aliases))))
            self.assertEqual(with_results[0][22:], ["独立诊断类别", "独立诊断状态", "独立诊断匹配数", "独立诊断总数"])
            for old, new in zip(empty[1:], with_results[1:], strict=True):
                self.assertEqual(new[:22], old[:22])
                self.assertEqual(old[22:], [""] * 4)
                expected = examples.get(new[0], {}).get(new[1])
                self.assertEqual(new[22:], list(map(str, expected.values())) if expected else [""] * 4)
            for case in ("unknown", "serving-b1-float16"):
                index.write_text(json.dumps({"EngramGateConvBwdOp": {case: examples["GLAFwdOp"]["prefill-2k-bfloat16"]}}))
                with self.assertRaisesRegex(ValueError, "独立诊断未匹配实际归属"):
                    inventory.case_matrix(data, aliases)

    def test_reject_unknown_or_duplicated_script_case(self):
        for label in ("unknown", "serving-b1-float16"):
            mod = SimpleNamespace(OP="EngramGateConvBwdOp", CASES={label: {}})
            with patch.object(inventory, "import_module", return_value=mod):
                with self.assertRaisesRegex(ValueError, "清单外或重复归属"):
                    inventory.render()


if __name__ == "__main__":
    unittest.main()

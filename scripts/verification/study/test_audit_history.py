"""核对生成表与 2af15796 快照，不执行算子。"""
import csv
import json
import unittest
from collections import Counter

from study import audit_history as audit


class HistoryTest(unittest.TestCase):
    def test_historical_metrics_stay_separate_from_study(self):
        with (audit.REPORT / "cases.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len({(r["算子"], r["用例"]) for r in rows}))
        self.assertEqual(Counter(r["历史MFU判定"] for r in rows), {"过线": 19, "未过线": 653, "缺值": 132})
        for r in rows:
            if r["历史950_MFU_pct"]:
                diff = float(r["历史950_MFU_pct"]) - float(r["清单目标_pct"])
                self.assertAlmostEqual(float(r["MFU差值_百分点"]), diff)
                self.assertEqual(r["历史MFU判定"] == "过线", diff > 0)
                self.assertFalse(r["历史缺值原因"])
            else:
                self.assertTrue(r["历史缺值原因"])
                self.assertFalse(r["MFU差值_百分点"])
        topp = [r for r in rows if r["算子"] == "TopPMaskFwdOp"]
        self.assertEqual(len(topp), 9)
        self.assertTrue(all(r["910复验状态"] == "verified" and r["910最近批次"] == "native" for r in topp))

    @classmethod
    def setUpClass(cls):
        with (audit.REPORT / "history-audit.csv").open(encoding="utf-8") as file:
            cls.rows = list(csv.DictReader(file))

    def test_exact_coverage(self):
        _, missing = audit.gaps()
        self.assertEqual(len(missing), 12)
        self.assertEqual(len(self.rows), 108)
        self.assertEqual({(r["op"], r["ledger_case"]) for r in self.rows},
                         {(op, name) for op, names in missing.items() for name in names})
        self.assertEqual(Counter(r["status"] for r in self.rows),
                         {"规格候选": 89, "内核拒绝": 10, "参考回退": 2, "未验证": 7})

    def test_no_unattributed_time(self):
        for row in self.rows:
            file, _, pointer = row["source"].partition("#")
            record = json.loads((audit.ROOT / file).read_text("utf-8"))
            self.assertEqual(record["op"], row["op"])
            if pointer:
                _, key, index = pointer.split("/")
                record = record[key][int(index)]
                self.assertEqual(record["case"], row["ledger_case"])
            else:
                self.assertEqual(record["case"], "")
            self.assertEqual(str(record.get("t_us", "")), row["observed_event_us"])
            self.assertEqual(str(record.get("cont_us", "")), row["observed_cont_us"])
            if row["observed_event_us"]:
                self.assertTrue(record.get("verified") is False or "回退" in record.get("note", ""))

    def test_manifest_ids(self):
        aliases = [r for r in self.rows if r["manifest_case"] != r["ledger_case"]]
        self.assertEqual(len(aliases), 5)
        for row in aliases:
            self.assertEqual(row["op"], "GQAVarlenFwdOp")
            self.assertEqual(row["manifest_case"], row["ledger_case"] + "-bfloat16")
        self.assertEqual([r["manifest_case"] for r in self.rows if r["gpu_spec"] == "无同名项"],
                         ["q35-397b-tp8-4x2048-float16"])

    def test_reject_regular_timed_case(self):
        with self.assertRaisesRegex(ValueError, "待核对的计时证据"):
            list(audit.observations("GDNFwdOp", ["decode-b8-float16"]))

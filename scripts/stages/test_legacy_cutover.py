"""Keep the old-delivery audit and the active development registry in agreement."""
import json
import unittest

from check import HERE, RULES, active_case_set, active_case_source


class LegacyCutoverTest(unittest.TestCase):
    def test_catalog_coverage_and_activation(self):
        audit = json.loads((HERE / "legacy_cutover_audit.json").read_bytes())
        rows = audit["operators"]
        self.assertEqual(rows.keys(), RULES.keys())
        for op, row in rows.items():
            with self.subTest(op=op):
                self.assertIn(row["status"], ("active", "equivalent", "verified", "gap"))
                if row["status"] == "gap":
                    self.assertTrue(row["blocker"])
                else:
                    self.assertTrue(row["evidence"])
                    self.assertTrue(row["protocol"])
                self.assertEqual(bool(row.get("case_set")), row["status"] in ("active", "verified"))
                self.assertEqual(row.get("case_set"), active_case_set(op))
                sources = {"active": "legacy_delivery", "verified": "legacy_delivery",
                           "equivalent": "team_r35", "gap": "team_manifest"}
                self.assertEqual(active_case_source(op), sources[row["status"]])

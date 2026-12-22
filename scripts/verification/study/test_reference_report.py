"""The diagnostic path cannot create dual-seed jobs, nor merge ambiguous case IDs."""
import unittest

from study.reference_plan import match
from study.reference_report import reconcile


class ReferenceTest(unittest.TestCase):
    def test_unambiguous_identity(self):
        a = dict(case="decode-bfloat16", short="decode-bfloat16", label="decode")
        b = dict(case="decode-float16", short="decode-float16", label="decode")
        self.assertEqual(match(["decode", "decode-bf16", "decode #2"], [a, b]), {"decode-bf16": a})
        self.assertEqual(match(["decode", "decode-bfloat16"], [a]), {})

    def test_result_coverage(self):
        plan = [dict(op="X", source="tree", case="a", ledger="old", size=7)]
        row = dict(plan[0], size="7", status="matched", checked="1", total="1",
                   stage="compare", kind="exact", seed="75", max_abs="0.01")
        self.assertEqual(reconcile(plan, [row]), {"X": {"old": "matched"}})
        self.assertEqual(reconcile([dict(plan[0], ledger="")], [dict(row, ledger="")]), {})
        for change in ({"seed": "193"}, {"case": "other"}, {"kind": "partial"}, {"checked": "0"},
                       {"stage": "inputs"}, {"total": "2"}, {"max_abs": "inf"}, {"ledger": ""}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconcile(plan, [dict(row, **change)])
        with self.assertRaises(ValueError):
            reconcile(plan, [])
        self.assertEqual(reconcile(plan, [dict(row, status="error", stage="npu_reference")]),
                         {"X": {"old": "error"}})

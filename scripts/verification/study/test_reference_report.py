"""The diagnostic path cannot create dual-seed jobs, nor merge ambiguous case IDs."""
import io
import json
import unittest
from unittest.mock import Mock, patch

from study.reference_plan import ASCEND, ROOT, build, match
from study.reference_report import extended_plan, reconcile


class ReferenceTest(unittest.TestCase):
    def test_engram_backward_frozen_labels_and_new_plan(self):
        op = "EngramGateConvBwdOp"
        names = ["train-s64-float16", "train-s128-bfloat16", "train-s96-bfloat16"]
        ledger = json.loads((ROOT / "scripts/verification/ledger/data/base.json").read_bytes())
        ids = [r["name"] for r in ledger["byOp"][op]["cases"]]
        targets = [name + " #2" for name in names]
        self.assertEqual(ids[:6], names + targets)
        specs = [dict(op=op, source=ASCEND, case=n, short=n, label=n.rsplit("-", 1)[0], size=i)
                 for i, n in enumerate([*names, "train-s32-float16"], 1)]
        frozen = [dict(r, ledger=r["case"] if r["case"] in names else "") for r in specs]
        rows = [dict(r, size=str(r["size"]), status="matched", checked="6", total="6",
                     stage="compare", kind="exact", seed="75", max_abs="0.001") for r in frozen]
        expected = {op: dict.fromkeys(targets, "matched")}
        self.assertEqual(reconcile(frozen, rows), expected)
        self.assertEqual([r["ledger"] for r in rows], names + [""])
        with self.assertRaises(ValueError):
            reconcile(frozen, [dict(rows[0], ledger=targets[0]), *rows[1:]])

        matrix = Mock()
        matrix.open.return_value = io.StringIO("算子,用例,910复验状态\n" + "".join(
            f"{op},{name},未测\n" for name in ids))
        with patch("study.reference_plan.subprocess.check_output", side_effect=[json.dumps(specs), "[]"]):
            future = build(matrix)
        self.assertEqual([r["ledger"] for r in future], targets)
        self.assertEqual([r["case"] for r in future], names)
        self.assertEqual(reconcile(future, [dict(r, ledger=k) for r, k in zip(rows, targets)]), expected)

    def test_extended_scope(self):
        cases = [dict(op=op, size=gib * 1024**3, case=str(i)) for i, (op, gib) in enumerate((
            ("MLAVarlenBwdOp", 10), ("DSADenseFwdOp", 1), ("TopKSelectFwdOp", 8),
            ("MoEGroupedGemmFwdOp", 7), ("DSADenseFwdOp", 1), ("DeltaNetFwdOp", 1)))]
        rows = [dict(r, status=status, reason=reason) for r, (status, reason) in zip(cases, (
            ("skipped", "spec_gt_6GiB"), ("timeout", "-14"), ("skipped", "spec_gt_6GiB"),
            ("skipped", "spec_gt_6GiB"), ("matched", ""), ("skipped", "needs_fla")))]
        self.assertEqual(extended_plan(cases, rows), [cases[3], cases[1], cases[0]])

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

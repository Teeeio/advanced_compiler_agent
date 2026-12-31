"""离线合成样本只用于验证口径，不产生验收记录。"""
import hashlib
import json
from collections import Counter
import unittest
from xml.etree import ElementTree as ET

from acceptance import EVIDENCE, ROOT, review, template
from check import CASES, RULES, active_case_set, development_cases, seed_for
from precision_rules import kind_for


class AcceptanceTest(unittest.TestCase):
    def fill(self, op, category):
        self.op = op
        self.data = template(op)
        self.data.update(dict.fromkeys(EVIDENCE, "unit-test"))
        self.data.update(confirmed_manifest=True, exclusive=True, warmup=3,
                         peak_flops_s=1e16, peak_bytes_s=1e6)
        self.manifest = dict(op=op, category=category, precision=dict(metric="tileops"))
        self.xml = ET.fromstring("<testsuite><testcase/></testsuite>")
        for i, (cid, row) in enumerate(self.data["cases"].items()):
            width = len(row["outputs"])
            runs = [dict(case_id=cid, repeat=j, seed=row["seed"], gpu_sha256="a"*64,
                         case_set=self.data["case_set"],
                         method=row["method"], kind=row["comparator"],
                         checked_outputs=width, total_outputs=width, max_abs_err=err, passed=True)
                    for j, err in enumerate([0.001, 0.01, 0.002], 1)]
            row.update(precision_runs=runs, samples_ms=[30, 1, 2],
                       read_write_bytes=2000 if i else 1000, bytes_source="msprof", bytes_evidence="trace")

    def setUp(self):
        self.fill("AddFwdOp", "other")

    def run_review(self):
        return review(self.op, self.data, self.manifest, self.xml)

    def test_raw_sources_and_catalog(self):
        sources = {"MFU口径": "2afb852b05e377a9132bb53f46571cae45e017c586034dac63780100af4c0b52",
                   "性能标准": "b6804ac89784bc00cb53d477d8c93ac469139dc9bd30ca9c64a4c4a77b0bf044",
                   "正确性标准": "a309ba2fc321f744e3136556b994630a9b4f9f7f5cd6a653d6f3dfa8cf4fca0e",
                   "精度标准": "bab2dbf6afe265a01c7ac823ef087cc558f1c3c9f30085b48e336762d8d59c12"}
        for name, expected in sources.items():
            src = ROOT / f"docs/acceptance/02-验收口径/{name}.md"
            self.assertEqual(hashlib.sha256(src.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected)
        self.assertEqual(len(RULES), 75)
        native_counts = Counter()
        for op, rule in RULES.items():
            native_counts.update(kind_for(op, c["params"]) for c in CASES[op].values())
            data = json.loads(json.dumps(template(op), allow_nan=False))
            case_set = active_case_set(op)
            self.assertEqual(data["case_set"], case_set)
            self.assertEqual(data["metric"], rule["metric"])
            self.assertEqual(data["target_pct"], rule["target"])
            cases = development_cases(op, case_set)
            self.assertEqual(data["cases"].keys(), cases.keys())
            for cid, row in data["cases"].items():
                self.assertEqual(row["params"], cases[cid]["params"])
                self.assertEqual(row["outputs"], cases[cid]["outputs"])
                self.assertEqual(row["seed"], seed_for(op, cid, case_set))
        self.assertEqual(native_counts, {"exact": 454, "custom": 597, "partial": 9})

    def test_profile_version_binds_original_receipts(self):
        self.fill("MoEPostPermuteFwdOp", "other")
        case_set = self.data.pop("case_set")
        self.assertEqual(len(self.data["cases"]), 7)
        self.assertEqual(len(CASES[self.op]), 9)
        with self.assertRaisesRegex(ValueError, "复测用例版本"):
            self.run_review()
        self.data["case_set"] = case_set
        row = next(iter(self.data["cases"].values()))
        receipt = row["precision_runs"][0]
        receipt.pop("case_set")
        with self.assertRaisesRegex(ValueError, "比较记录用例版本"):
            self.run_review()
        receipt["case_set"] = case_set
        self.assertEqual(self.run_review()["case_set"], case_set)

    def test_unprofiled_operator_accepts_existing_unversioned_evidence(self):
        self.assertIsNone(self.data.pop("case_set"))
        for row in self.data["cases"].values():
            for receipt in row["precision_runs"]:
                del receipt["case_set"]
        self.assertIsNone(self.run_review()["case_set"])

    def test_rope_profile_requires_both_outputs_and_rejects_old_ids(self):
        self.fill("RoPEFwdOp", "other")
        self.assertEqual(self.data["case_set"], "rope-round11")
        self.assertEqual(len(self.data["cases"]), 7)
        self.assertFalse(self.data["cases"].keys() & CASES[self.op].keys())
        self.assertEqual({row["seed"] for row in self.data["cases"].values()}, {0})
        cid = "llama3-8b-decode-b64-bfloat16"
        row = self.data["cases"][cid]
        receipt = row["precision_runs"][0]
        receipt["checked_outputs"] = 1
        with self.assertRaisesRegex(ValueError, "全部输出"):
            self.run_review()
        receipt["checked_outputs"] = 2
        self.assertEqual(self.run_review()["case_set"], "rope-round11")
        self.data["cases"][next(iter(CASES[self.op]))] = self.data["cases"].pop(cid)
        with self.assertRaisesRegex(ValueError, "全部团队 case_id"):
            self.run_review()

    def test_unbounded_cumsum_and_legacy_import(self):
        from precision_rules import json_params
        self.fill("SSDChunkCumsumFwdOp", "other")
        rows = self.data["cases"]
        self.assertEqual(len(rows), 5)
        for row in rows.values():
            self.assertEqual(row["params"]["dt_max"], "Infinity")
            self.assertEqual(json_params(dict(row["params"], dt_max=float("inf"))), row["params"])
        self.assertEqual(len(self.run_review()["cases"]), 5)

    def test_median_then_equal_case_weight(self):
        result = self.run_review()
        self.assertAlmostEqual(result["average_pct"], 100 - 50 / len(self.data["cases"]))
        first = next(iter(result["cases"].values()))
        self.assertEqual((first["min_ms"], first["median_ms"], first["max_ms"]), (1, 2, 30))
        self.assertEqual(first["max_abs_err"], 0.01)
        self.assertEqual(first["MBU"], 50)
        self.assertLess(first["MFU"], 1)
        self.assertIn("待人工", result["performance"])
        self.data["peak_bytes_s"] = 2e6
        self.assertIn("未授予豁免", self.run_review()["performance"])

    def test_compute_metric(self):
        self.fill("Conv2dFwdOp", "cv")
        result = self.run_review()
        self.assertEqual(result["metric"], "MFU")
        self.assertAlmostEqual(result["average_pct"],
                               sum(c["MFU"] for c in result["cases"].values()) / len(result["cases"]))

    def test_partial_never_certifies(self):
        self.fill("DeltaNetChunkFwdOp", "other")
        with self.assertRaisesRegex(ValueError, "S, Aw, Au, w, u"):
            self.run_review()

    def test_mixed_rule_and_cross_case_receipts(self):
        self.fill("GQADenseFwdOp", "other")
        decode, prefill = self.data["rule"]["methods"]
        rows = list(self.data["cases"].values())
        self.assertEqual(Counter(r["method"] for r in rows), {decode: 26, prefill: 3})
        next(r for r in rows if r["method"] == prefill)["precision_runs"][0]["method"] = decode
        with self.assertRaisesRegex(ValueError, "原生比较器"):
            self.run_review()
        self.fill("MLAKVCacheWriteFwdOp", "other")
        rows = list(self.data["cases"].values())
        self.assertEqual(Counter(r["comparator"] for r in rows), {"exact": 3, "custom": 3})
        rows[0]["precision_runs"] = rows[1]["precision_runs"]
        with self.assertRaisesRegex(ValueError, "用例"):
            self.run_review()

    def test_sampling_needs_distribution_check_each_round(self):
        for op in ("ChainSpeculativeSamplingFwdOp", "SamplingFromProbsFwdOp"):
            self.fill(op, "other")
            with self.assertRaisesRegex(ValueError, "分布检查"):
                self.run_review()
            for row in self.data["cases"].values():
                for run in row["precision_runs"]:
                    run["probe_passed"] = True
            self.run_review()

    def test_evidence_gaps(self):
        row = next(iter(self.data["cases"].values()))
        last = row["precision_runs"][-1]
        for obj, field, value in [
            (self.data, "metric", "MFU"), (self.data, "exclusive", False), (self.data, "confirmed_manifest", None),
            (self.data, "gpu_reference", ""), (self.data, "cases", {}), (self.data, "peak_source", ""),
            (self.manifest["precision"], "metric", "rel_err"), (row, "precision_runs", []),
            (row, "seed", -1), (row, "samples_ms", [1, 2]), (row, "bytes_evidence", ""),
            (row, "bytes_source", "unknown"), (last, "repeat", 1), (last, "passed", False),
            (last, "gpu_sha256", "b"*64), (last, "checked_outputs", 0), (last, "max_abs_err", float("nan")),
            (last, "kind", "custom"), (last, "method", "wrong"), (last, "seed", 42)
        ]:
            with self.subTest(field=field):
                saved = obj[field]
                obj[field] = value
                with self.assertRaises(ValueError):
                    self.run_review()
                obj[field] = saved
        self.xml = ET.fromstring("<testsuite><testcase><skipped/></testcase></testsuite>")
        with self.assertRaisesRegex(ValueError, "pytest"):
            self.run_review()

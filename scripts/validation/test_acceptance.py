"""离线合成样本只用于验证口径，不产生验收记录。"""
import hashlib
import unittest
from xml.etree import ElementTree as ET

from acceptance import CASES, EVIDENCE, ROOT, RULES, review, template


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.op = "AddFwdOp"
        self.data = template(self.op)
        self.data.update(dict.fromkeys(EVIDENCE, "unit-test"))
        self.data.update(confirmed_manifest=True, exclusive=True, warmup=3,
                         peak_flops_s=1e16, peak_bytes_s=1e6)
        self.manifest = dict(op=self.op, category="other", precision=dict(metric="rel_err", threshold=0.01))
        self.xml = ET.fromstring("<testsuite><testcase/></testsuite>")
        for i, (cid, row) in enumerate(self.data["cases"].items()):
            row.update(gpu_passed_outputs=CASES[self.op][cid]["outputs"],
                       precision_values=[0.001, 0.01, 0.002], samples_ms=[30, 1, 2],
                       read_write_bytes=2000 if i else 1000, bytes_source="msprof", bytes_evidence="trace")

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
        for op, rule in RULES.items():
            data = template(op)
            self.assertEqual(data["metric"], rule["metric"])
            self.assertEqual(data["target_pct"], rule["target"])
            self.assertEqual(data["cases"].keys(), CASES[op].keys())

    def test_median_then_equal_case_weight(self):
        result = self.run_review()
        self.assertAlmostEqual(result["average_pct"], 100 - 50 / len(self.data["cases"]))
        first = next(iter(result["cases"].values()))
        self.assertEqual((first["min_ms"], first["median_ms"], first["max_ms"]), (1, 2, 30))
        self.assertEqual(first["worst"], 0.01)
        self.assertEqual(first["MBU"], 50)
        self.assertLess(first["MFU"], 1)
        self.assertIn("待人工", result["performance"])
        self.data["peak_bytes_s"] = 2e6
        self.assertIn("未授予豁免", self.run_review()["performance"])

    def test_compute_metric_and_cosine(self):
        self.op = "Conv2dFwdOp"
        self.manifest.update(op=self.op, category="cv", precision=dict(metric="cos_sim", threshold=0.99))
        sample = template(self.op)
        self.data.update({key: sample[key] for key in ("operator", "cases", "target_pct", "metric")})
        for cid, row in self.data["cases"].items():
            row.update(gpu_passed_outputs=CASES[self.op][cid]["outputs"], precision_values=[1, 0.99, 1],
                       samples_ms=[1, 1, 1], read_write_bytes=1000, bytes_source="estimated", bytes_evidence="1x")
        result = self.run_review()
        self.assertEqual(result["metric"], "MFU")
        self.assertAlmostEqual(result["average_pct"], sum(c["MFU"] for c in result["cases"].values()) / len(result["cases"]))
        row["precision_values"] = [1, 0.98, 1]
        with self.assertRaisesRegex(ValueError, "余弦"):
            self.run_review()

    def test_evidence_gaps(self):
        row = next(iter(self.data["cases"].values()))
        for obj, field, value in [
            (self.data, "metric", "MFU"), (self.data, "exclusive", False), (self.data, "confirmed_manifest", None),
            (self.data, "gpu_reference", ""), (self.data, "cases", {}), (self.data, "peak_source", ""),
            (self.manifest["precision"], "threshold", None), (row, "gpu_passed_outputs", []),
            (row, "seed", -1), (row, "samples_ms", [1, 2]), (row, "precision_values", [0, 0, 0.02]),
            (row, "bytes_evidence", ""), (row, "bytes_source", "unknown")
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

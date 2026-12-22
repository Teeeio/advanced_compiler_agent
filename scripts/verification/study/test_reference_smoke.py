"""检查历史参考可执行性证据。无需重新运行全部 PyTorch 参考。"""
import csv
import unittest

from study import reference_smoke as smoke


class ReferenceSmokeTest(unittest.TestCase):
    def test_snapshot(self):
        with smoke.OUTPUT.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ops = {p.parent.name for p in (smoke.ROOT / "operators").glob("*/MANIFEST.yaml")}
        self.assertEqual(len(rows), len(ops))
        self.assertEqual({r["op"] for r in rows}, ops)
        kda = next(r for r in rows if r["op"] == "KDAFwdOp")
        self.assertEqual(kda["case"], "kda-tp1-decode-b1-bfloat16")
        self.assertEqual(kda["cpu_outputs"], "bfloat16[1,1,32,128]|float32[1,32,128,128]")
        by_name = {r["op"]: r for r in rows}
        self.assertEqual(by_name["NSAVarlenFwdOp"]["source"], smoke.GPU)
        self.assertIn("分块", by_name["NSAVarlenFwdOp"]["selection"])
        self.assertEqual(by_name["GQAPagedFwdOp"]["case"], "gpt-oss-sink-mixed-bfloat16-bfloat16")
        self.assertIn("index_cpu", by_name["GQAPagedFwdOp"]["selection"])
        self.assertEqual(by_name["GQAVarlenFwdOp"]["case"], "llama-8b-uniform-bfloat16")
        for op in ("DeltaNetChunkBwdOp", "GLAChunkBwdOp", "DSADenseFwdOp", "GQABwdOp",
                   "GQADenseBwdOp", "GQADenseFwdOp", "PagedKVCacheGatherFwdOp",
                   "MLADecodeWithKVCacheFwdOp", "MLAPagedFwdOp", "NSACompressedVarlenFwdOp",
                   "NSATopKVarlenFwdOp", "NSAVarlenFwdOp", "GQAPagedFwdOp", "GQAVarlenFwdOp"):
            self.assertEqual(by_name[op]["status"], "cpu_reference_ran", op)
        for row in rows:
            self.assertIn(row["source"], (smoke.ASCEND, smoke.GPU))
            self.assertTrue(row["case"])
            self.assertTrue(row["selection"])
            self.assertNotRegex(row["reason"], r"[a-zA-Z]:[\\/]|/home/|/Users/")
            self.assertIn("=", row["spec_tensors"])
            self.assertIn(row["status"], ("cpu_reference_ran", "unavailable", "skipped"))
            if row["status"] == "cpu_reference_ran":
                self.assertFalse(row["reason"])
                self.assertTrue(row["reference"].startswith("workloads."))
                self.assertIn("[", row["cpu_inputs"])
                self.assertIn("[", row["cpu_outputs"])
            else:
                self.assertTrue(row["reason"])
                self.assertFalse(row["cpu_outputs"])

    def test_no_kernel_and_memory_budget(self):
        for name in ("tileops.kernels", "tileops.ops", "tileops.transform", "fla", "tilelang", "triton"):
            with self.assertRaises(ImportError):
                smoke.ReferenceOnly().find_spec(name, None)
        self.assertTrue(smoke.skip_reason("HadamardTransformFwdOp", 1))
        self.assertTrue(smoke.skip_reason("FusedMoEFwdOp", 1 << 30))
        self.assertIn("反量化", smoke.skip_reason("MoEGroupedGemmFP8FwdOp", 110698560))
        self.assertIn("衰减", smoke.skip_reason("SSDChunkScanFwdOp", 104988672))
        self.assertFalse(smoke.skip_reason("DSADenseFwdOp", 140591360))
        self.assertFalse(smoke.skip_reason("KDAFwdOp", 5 * smoke.MIB))

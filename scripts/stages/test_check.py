"""Run python -B -m unittest discover -s scripts/stages. No device or token required."""
import hashlib
import json
import unittest
from unittest.mock import patch

from check import (BACKFILL, CASES, ENTRIES, FP8_INDEXER, PEAKS, RULES, check, check_merge,
                   active_case_set, declared_bytes, development_cases, development_peaks, fingerprint,
                   passing_score, require_current_case_set, seed_for)
from ci import confirmation, rejection, scope
from development_profiles import PROFILES
from report import operator_report, overview, pending_report

OP = "AmaxFwdOp"
ENTRY = "candidate/amax.py"


def sample(score=91):
    # Synthetic timing windows exercise the rules in isolation.
    rows = []
    for cid, c in CASES[OP].items():
        ms = c["declared_bytes"] * 1e5 / (score * PEAKS["mbu"])
        seed = int.from_bytes(hashlib.sha256(f"{OP}::{cid}".encode()).digest()[:4], "little")
        rows.append(dict(c, op=OP, seed=seed, case_id=cid, status="measured",
                         correctness=dict(checked_outputs=1, total_outputs=1, unchecked_reason=None, max_abs_err=0),
                         backend="example", latency_ms=ms, samples_ms=[ms]*15, records=[dict(latency_ms=ms)]*15,
                         mbu_pct=score, mfu_pct=c["flops"] * 1e5 / ms / PEAKS["mfu"]))
    return rows


def fixture(stage, rows):
    data = b"\n".join(json.dumps(r).encode() for r in rows)
    meta = dict(stage=stage, operator=OP, status="active", owner="fixture", route="AscendNPU-IR",
                summary="test", next="test", blocker="", candidate_sha256=hashlib.sha256(b"test").hexdigest(),
                results_sha256=hashlib.sha256(data).hexdigest())
    files = {"submission.json": json.dumps(meta).encode(), ENTRY:b"test"}
    if rows:
        env = dict(device="Ascend950PR_9579", protocol="test", source_sha256="a"*64, tilelang="0.1.15",
                   artifact_sha256=meta["candidate_sha256"],
                   selected=[[OP, r["case_id"]] for r in rows], metric="mean_device_busy_union_ms",
                   warmup=3, repeats=15, flush_bytes=1<<30, torch="2.13.0+cpu", torch_npu="2.13.0.rc1",
                   mbu_peak=PEAKS["mbu"], mfu_peak=PEAKS["mfu"], python="3.12.9 (test)",
                   cann=dict.fromkeys(["CANN","COMPILER","TOOLKIT","OPP","RUNTIME","DRIVER"],"9.2.0"))
        files.update({"environment.json": json.dumps(env).encode(), "results.jsonl":data})
    if stage == "candidate":
        files["candidate/README.md"] = b"test"
        files["experience.md"] = "\n".join(f"# {t}\nlong-seq-bfloat16"
            for t in ("优化原理","实测结果","局限与回退","下一步")).encode()
    return files


def development_fixture(op, *, partial=False, stage="candidate", score=92):
    profile = PROFILES[op]
    cases = development_cases(op, profile["id"])
    peaks = development_peaks(op, profile["id"])
    rows = []
    metric = RULES[op]["metric"].lower()
    quantity = "flops" if metric == "mfu" else "declared_bytes"
    for cid, case in (list(cases.items())[:-1] if partial else cases.items()):
        active_experts = {"active_experts": case["params"]["top_k"]} if case["declared_bytes"] is None else {}
        bytes_accessed = declared_bytes(case, active_experts)
        amount = case[quantity] if quantity == "flops" else bytes_accessed
        latency = amount * 1e5 / (score * peaks[metric])
        repeats = profile["protocol"]["repeats"]
        if isinstance(repeats, dict):
            repeats = repeats[cid]
        samples = [latency] * repeats
        if repeats > 1:
            if profile["protocol"]["case_reduce"] == "mean":
                samples = [latency / 2] * (repeats - 1) + [latency * (repeats + 1) / 2]
            else:
                samples[-1] *= 10
        outputs = len(case["outputs"])
        rows.append(dict(op=op, case_id=cid, params=case["params"],
                         seed=seed_for(op, cid, profile["id"]), status="measured", backend="fixture",
                         correctness=dict(checked_outputs=outputs, total_outputs=outputs,
                                          unchecked_reason=None, max_abs_err=0),
                         samples_ms=samples, records=[dict(latency_ms=n) for n in samples],
                         latency_ms=latency, declared_bytes=bytes_accessed, flops=case["flops"],
                         mbu_pct=bytes_accessed * 1e5 / (latency * peaks["mbu"]),
                         mfu_pct=case["flops"] * 1e5 / (latency * peaks["mfu"]), **active_experts))
    files = fixture(stage, rows)
    meta = dict(json.loads(files["submission.json"]), operator=op, case_set=profile["id"])
    env = dict(json.loads(files["environment.json"]), **profile["protocol"], case_set=profile["id"],
               selected=[[op, r["case_id"]] for r in rows], mbu_peak=peaks["mbu"], mfu_peak=peaks["mfu"])
    files["submission.json"] = json.dumps(meta).encode()
    files["environment.json"] = json.dumps(env).encode()
    if stage == "candidate":
        files["experience.md"] = files["experience.md"].replace(b"long-seq-bfloat16", rows[0]["case_id"].encode())
    return files


def paired_fixture(op=OP, *, stage="optimization", partial=False, change=None):
    files = development_fixture(op, stage=stage, partial=partial, score=76 if stage == "candidate" else 64)
    rows = [json.loads(line) for line in files["results.jsonl"].splitlines()]
    env = dict(json.loads(files["environment.json"]), warmup=3, repeats=30,
               case_reduce="mean_of_order_scores", orders=["forward", "reverse"])
    for row in rows:
        # At 0.5x and 2x the original latency, both the average latency and the
        # average of the two rates are 1.25x their respective original values.
        row["records"] = [dict(order=order, latency_ms=t * scale)
                          for order, scale in (("forward", 0.5), ("reverse", 2))
                          for t in row["samples_ms"]]
        row["samples_ms"] = [r["latency_ms"] for r in row["records"]]
        for key in ("latency_ms", "mbu_pct", "mfu_pct"):
            row[key] *= 1.25
    if change:
        change(rows[0], env)
    data = b"\n".join(json.dumps(row).encode() for row in rows)
    meta = dict(json.loads(files["submission.json"]), route="OpenTileIR", results_sha256=hashlib.sha256(data).hexdigest())
    files.update({"results.jsonl": data, "submission.json": json.dumps(meta).encode(),
                  "environment.json": json.dumps(env).encode()})
    return files


class StageTest(unittest.TestCase):
    def test_amax_paired_scores(self):
        row, results, _ = check(OP, paired_fixture())
        self.assertEqual(row["case_reduce"], "mean_of_order_scores")
        self.assertEqual(row["tested"], 5)
        self.assertAlmostEqual(row["score"], 80)  # (128 + 32) / 2, not the pooled 51.2
        report = operator_report(row, development_cases(OP, row["case_set"]), results, "")
        self.assertIn("正反序", report)
        for field in ("mbu_pct", "mfu_pct"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "无法复算"):
                check(OP, paired_fixture(change=lambda r, e: r.update({field: r[field] / 1.25**2})))

    def test_amax_paired_protocol_requires_both_orders_and_every_case(self):
        for field, change in (
            ("warmup", lambda r, e: e.update(warmup=2)),
            ("repeats", lambda r, e: e.update(repeats=15)),
            ("orders", lambda r, e: e.update(orders=["reverse", "forward"])),
            ("record order", lambda r, e: r["records"][14].update(order="reverse")),
            ("short run", lambda r, e: r.update(records=r["records"][:-1], samples_ms=r["samples_ms"][:-1])),
            ("not measured", lambda r, e: r.update(status="verified", samples_ms=[], records=[])),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(OP, paired_fixture(change=change))
        with self.assertRaisesRegex(ValueError, "完整实测"):
            check(OP, paired_fixture(partial=True))

    def test_paired_protocol_only_for_amax_s3(self):
        for stage in ("correctness", "candidate"):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "仅适用"):
                check(OP, paired_fixture(stage=stage))
        with self.assertRaisesRegex(ValueError, "仅适用"):
            check("GLAChunkBwdOp", paired_fixture("GLAChunkBwdOp"))

    def test_historical_backfills_and_ordinary_submissions(self):
        self.assertEqual(len(BACKFILL), 24)
        self.assertTrue(BACKFILL <= RULES.keys())
        for op in RULES:
            for stage in ("migration", "correctness", "optimization"):
                row = dict(operator=op, stage=stage)
                if op in BACKFILL:
                    with self.assertRaisesRegex(ValueError, "补交需要 S4"):
                        check_merge(row, None)
                else:
                    check_merge(row, None)
            check_merge(dict(operator=op, stage="candidate"), None)
        for reason in ("S4 未达到目标，平均 MFU 49.000%，目标 50%",
                       "S4 要求完整且正确的全量测试，已测 1/17 例"):
            text = rejection("DSADenseFwdOp", reason, "a"*40)
            self.assertIn("维护者", text)
            self.assertNotIn("S3", text)

    def test_protected_score_is_recomputed_across_routes(self):
        self.assertIsNone(passing_score(OP, fixture("optimization", sample(89))))
        self.assertIsNone(passing_score(OP, fixture("optimization", sample(97)[:1])))
        for stage in ("optimization", "candidate"):
            baseline = passing_score(OP, fixture(stage, sample(91)))
            self.assertAlmostEqual(baseline, 91)
            with self.assertRaisesRegex(ValueError, "已有达标版本"):
                check_merge(check(OP, fixture("migration", []))[0], baseline)
            for score in (91, 92):
                check_merge(check(OP, fixture("candidate", sample(score)))[0], baseline)
            row = check(OP, fixture("candidate", sample(90.5)))[0]
            row["route"] = "OpenTileIR"
            with self.assertRaisesRegex(ValueError, "回退"):
                check_merge(row, baseline)

    def test_development_profiles_preserve_coverage_and_median(self):
        for op, profile in PROFILES.items():
            with self.subTest(op=op):
                case_set = active_case_set(op)
                self.assertEqual(case_set, profile["id"])
                files = development_fixture(op)
                row, results, _ = check(op, files)
                self.assertEqual(row["case_set"], case_set)
                self.assertEqual(row["tested"], len(profile["cases"]))
                self.assertAlmostEqual(row["score"], 92)
                require_current_case_set(op, row)
                with self.assertRaisesRegex(ValueError, "须在 submission.json 中声明"):
                    require_current_case_set(op, {})
                with self.assertRaisesRegex(ValueError, "全量测试"):
                    check(op, development_fixture(op, partial=True))
                env = json.loads(files["environment.json"])
                wrong_reduce = "mean" if env["case_reduce"] != "mean" else "median"
                files["environment.json"] = json.dumps(dict(env, case_reduce=wrong_reduce)).encode()
                with self.assertRaisesRegex(ValueError, "计时协议或硬件峰值"):
                    check(op, files)
                files["environment.json"] = json.dumps(dict(env, case_set="other")).encode()
                with self.assertRaisesRegex(ValueError, "case_set 与提交不符"):
                    check(op, files)
                self.assertEqual(set(results), set(profile["cases"]))

    def test_development_profile_per_case_samples_and_round_medians(self):
        op = "RoPEFwdOp"
        files = development_fixture(op)
        cases = list(PROFILES[op]["cases"])
        rows = [json.loads(line) for line in files["results.jsonl"].splitlines()]
        env = json.loads(files["environment.json"])
        meta = json.loads(files["submission.json"])
        repeats = {cid: 9 if i == 0 else 15 for i, cid in enumerate(cases)}
        seeds = {cid: i + 10 for i, cid in enumerate(cases)}
        protocol = dict(PROFILES[op]["protocol"], repeats=repeats, rounds=3,
                        case_reduce="median_of_round_medians")
        for r in rows:
            cid = r["case_id"]
            ms = r["latency_ms"]
            size = repeats[cid] // protocol["rounds"]
            # The round medians are 0.5×, 1× and 1.5×. High outliers
            # shift the pooled median for the 9-sample case.
            samples = [v * ms for f in (0.5, 1, 1.5) for v in [f] * (size - 1) + [10]]
            r.update(seed=seeds[cid], samples_ms=samples, records=[dict(latency_ms=x) for x in samples])
        data = b"\n".join(json.dumps(r).encode() for r in rows)
        files.update({"results.jsonl": data,
                      "environment.json": json.dumps(dict(env, **protocol)).encode(),
                      "submission.json": json.dumps(dict(meta, results_sha256=hashlib.sha256(data).hexdigest())).encode()})
        profile = dict(PROFILES[op], seed=seeds, protocol=protocol)
        with patch.dict(PROFILES, {op: profile}):
            row, measured, _ = check(op, files)
            self.assertAlmostEqual(row["score"], 92)
            self.assertEqual(len(measured[cases[0]]["samples_ms"]), 9)
            self.assertEqual(len(measured[cases[1]]["samples_ms"]), 15)
            report = operator_report(row, development_cases(op, profile["id"]), measured, "")
            self.assertIn("先取每轮样本的中位数，再取各轮中位数", report)
            files["environment.json"] = json.dumps(dict(env, **(protocol | {"rounds": 1}))).encode()
            with self.assertRaisesRegex(ValueError, "计时协议或硬件峰值不符"):
                check(op, files)

    def test_development_profile_comparison_and_rope_inputs(self):
        op = "RoPEFwdOp"
        files = development_fixture(op)
        row, results, _ = check(op, files)
        self.assertEqual(row["total"], len(CASES[op]))
        self.assertTrue(set(results).isdisjoint(CASES[op]))
        self.assertEqual({r["seed"] for r in results.values()}, {0})
        self.assertEqual(sorted(r["correctness"]["checked_outputs"] for r in results.values()), [1] + [2] * 6)
        check_merge(row, 99)
        with self.assertRaisesRegex(ValueError, "已有达标版本"):
            check_merge(dict(row, stage="optimization"), 99)
        with self.assertRaisesRegex(ValueError, "回退"):
            check_merge(row, 99, previous_case_set=row["case_set"])
        rows = [json.loads(r) for r in files["results.jsonl"].splitlines()]
        rows[-1]["case_id"] = next(iter(CASES[op]))
        payload = b"\n".join(json.dumps(r).encode() for r in rows)
        meta = dict(json.loads(files["submission.json"]), results_sha256=hashlib.sha256(payload).hexdigest())
        files.update({"results.jsonl": payload, "submission.json": json.dumps(meta).encode()})
        with self.assertRaisesRegex(ValueError, "不在清单内"):
            check(op, files)

    def test_receipts(self):
        version = "b" * 40
        for issue in ("S4 缺少 experience.md", "缺少实测环境 environment.json"):
            text = rejection(OP, issue, version)
            self.assertIn(issue, text)
            self.assertIn("未合并", text)
            self.assertIn("submit.py AmaxFwdOp", text)
        row, results, _ = check(OP, fixture("optimization", sample(76)))
        text = confirmation(row, results)
        for phrase in ("S3", "76.000%", "还差 14.000", "材料审核通过"):
            self.assertIn(phrase, text)
        row, results, _ = check(OP, fixture("optimization", sample(91)[:1]))
        self.assertIn("性能实测 1/5", confirmation(row, results))
        self.assertNotIn("平均 MBU", confirmation(row, results))

    def test_early(self):
        self.assertIsNone(check(OP,fixture("migration",[]))[0]["score"])
        early = sample()[:1]
        early[0]["status"] = "verified"
        self.assertEqual(check(OP,fixture("correctness",early))[0]["tested"],0)
        row, results, _ = check(OP, fixture("optimization",sample()[:2]))
        self.assertIsNone(row["score"])
        report = operator_report(dict(row, commit="a"*40, updated="2026-12-25",best=None),CASES[OP],results,"")
        self.assertIn("未提交",report)
        self.assertIn("尚未形成经验",report)

    def test_full(self):
        self.assertAlmostEqual(check(OP,fixture("candidate",sample(90)))[0]["score"],90)
        for stage, rows in (("candidate",sample(89)), ("candidate",sample()[:-1]), ("accepted",sample())):
            with self.assertRaises(ValueError):
                check(OP,fixture(stage,rows))
        f = fixture("candidate",sample())
        del f["experience.md"]
        with self.assertRaisesRegex(ValueError,"experience.md"):
            check(OP,f)

    def test_mismatches(self):
        for key, bad in [("mbu_pct",100),("samples_ms",[1]),("case_id","other"),("declared_bytes",0),
                         ("seed",0),("params",{}),("latency_ms",1)]:
            rows = sample()
            rows[0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(OP,fixture("candidate",rows))
        rows = sample()
        with self.assertRaises(ValueError):
            check(OP,fixture("optimization",rows+[rows[0]]))
        f = fixture("candidate",sample())
        f[ENTRY] = b"modified"
        with self.assertRaises(ValueError):
            check(OP,f)

    def test_scope(self):
        good = dict(filename="operators/AmaxFwdOp/submission/submission.json",status="added")
        self.assertEqual(scope([good]),OP)
        for path in (".github/workflows/test.yml","operators/FusedMoEFwdOp/submission/results.jsonl",
                     "operators/AmaxFwdOp/MANIFEST.yaml"):
            with self.assertRaises(ValueError):
                scope([good,dict(filename=path,status="modified")])

    def test_every_operator(self):
        self.assertEqual(set(CASES), set(RULES))
        self.assertEqual(len(RULES), 75)
        self.assertEqual(sum(len(c) for c in CASES.values()), 1060)
        self.assertEqual(sum(r["metric"] == "MFU" for r in RULES.values()), 10)
        index = overview([])
        for op, rule in RULES.items():
            with self.subTest(op=op):
                self.assertIn(f"operators/{op}.md", index)
                self.assertIn(rule["target"], (50, 80, 90))
                report = pending_report(op)
                for cid in development_cases(op, active_case_set(op)):
                    self.assertIn(f"| `{cid}` |", report)
                files = fixture("migration", [])
                files["candidate/" + ENTRIES.get(op, "kernel.py")] = files.pop(ENTRY)
                files["candidate/helpers/tile.mlir"] = b"synthetic"
                meta = dict(json.loads(files["submission.json"]), operator=op, route="OpenTileIR",
                            candidate_sha256=fingerprint(op, files))
                files["submission.json"] = json.dumps(meta).encode()
                self.assertIsNone(check(op, files)[0]["score"])
                rows = []
                key = rule["metric"].lower()
                peaks = development_peaks(op)
                for cid, case in CASES[op].items():
                    record = dict(op=op, case_id=cid, seed=seed_for(op, cid), params=case["params"],
                                  status="measured", backend="synthetic")
                    if case["declared_bytes"] is None:
                        record["active_experts"] = case["params"]["top_k"]
                    work = {"mbu": declared_bytes(case, record), "mfu": case["flops"]}
                    self.assertGreater(work[key], 0)
                    ms = work[key] * 1e5 / ((rule["target"] + 1) * peaks[key])
                    n = len(case["outputs"])
                    record.update(correctness=dict(checked_outputs=n, total_outputs=n, max_abs_err=0, unchecked_reason=None),
                                  latency_ms=ms, samples_ms=[ms]*15, records=[dict(latency_ms=ms)]*15,
                                  flops=work["mfu"], declared_bytes=work["mbu"],
                                  **{k+"_pct": v*1e5/ms/peaks[k] for k,v in work.items()})
                    rows.append(record)
                base = fixture("candidate", rows)
                base.pop(ENTRY)
                meta.update(stage="candidate", results_sha256=hashlib.sha256(base["results.jsonl"]).hexdigest())
                env = dict(json.loads(base["environment.json"]), artifact_sha256=meta["candidate_sha256"],
                           selected=[[op,c] for c in CASES[op]], **{k+"_peak": v for k,v in peaks.items()})
                files.update(base)
                files["submission.json"] = json.dumps(meta).encode()
                files["environment.json"] = json.dumps(env).encode()
                files["experience.md"] = base["experience.md"].replace(b"long-seq-bfloat16", rows[0]["case_id"].encode())
                row, results, lesson = check(op,files)
                self.assertAlmostEqual(row["score"], rule["target"] + 1)
                actual = operator_report(dict(row, commit="a"*40, updated="2026-12-25",best=None),
                                         CASES[op], results, lesson)
                self.assertIn("余量为 1.000", actual)
                if op == FP8_INDEXER:
                    self.assertEqual(756e12, row["mfu_peak"])
                    env["mfu_peak"] = PEAKS["mfu"]
                    for record in rows:
                        ms = record["latency_ms"] * 1.5
                        record.update(latency_ms=ms, samples_ms=[ms]*15, records=[dict(latency_ms=ms)]*15,
                                      mfu_pct=record["flops"] * 1e5 / (ms * PEAKS["mfu"]),
                                      mbu_pct=record["declared_bytes"] * 1e5 / (ms * PEAKS["mbu"]))
                    raw = "".join(json.dumps(record) + "\n" for record in rows).encode()
                    meta["results_sha256"] = hashlib.sha256(raw).hexdigest()
                    files.update({"submission.json": json.dumps(meta).encode(), "results.jsonl": raw,
                                  "environment.json": json.dumps(env).encode()})
                    with self.assertRaisesRegex(ValueError, "MFU 无法复算"):
                        check(op, files)
                    with patch("check.FP8_INDEXER_ARCHIVE", (meta["candidate_sha256"], meta["results_sha256"])):
                        corrected, _, _ = check(op, files)
                        self.assertEqual("optimization", corrected["stage"])
                        self.assertAlmostEqual((rule["target"] + 1) / 1.5, corrected["score"])
                        self.assertGreater(corrected["mfu_correction"]["original_score"], 100)
                        self.assertIsNone(passing_score(op, files))
                        self.assertEqual(raw, files["results.jsonl"])

    def test_mixed_files_and_incomplete_verification(self):
        f = fixture("optimization",sample()[:1])
        f["candidate/helpers/route.mlir"] = b"v1"
        a = fingerprint(OP, f)
        f["candidate/helpers/route.mlir"] = b"v2"
        self.assertNotEqual(a, fingerprint(OP, f))
        with self.assertRaises(ValueError):
            check(OP, f)
        r = sample()[0]
        r["correctness"]["total_outputs"] = 2
        with self.assertRaisesRegex(ValueError,"Verify"):
            check(OP, fixture("correctness", [r]))
        with self.assertRaisesRegex(ValueError,"S2"):
            check(OP, fixture("correctness", [dict(r, status="skipped", reason="skip", samples_ms=[])]))
        with self.assertRaisesRegex(ValueError,"active_experts"):
            declared_bytes(next(iter(CASES["FusedMoESharedExpertFwdOp"].values())), {})

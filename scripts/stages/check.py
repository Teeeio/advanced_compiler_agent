"""Validate data only. Never import or execute a submitted kernel."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "cases.json").read_bytes())
# Frozen on the 479b66f5 workloads, including active experts for the project seed.
RULES = {
    "AmaxFwdOp": ("amax.py", "MBU", 90, 3, 15),
    "FusedMoEExpertsFwdOp": ("fused_routed_expert.py", "MBU", 90, 2, 5),
    "FusedMoEFwdOp": ("fused_moe.py", "MBU", 90, 2, 5),
}
STAGES = ("migration", "correctness", "optimization", "candidate")
PEAKS = {"mbu": 1.6e12, "mfu": 378.4704e12}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def check(op, files):
    kernel, metric, target, warmup, repeats = RULES[op]
    cases = CASES[op]
    code = "candidate/" + kernel
    allowed = {"submission.json", code, "candidate/README.md", "environment.json", "results.jsonl", "experience.md"}
    require(files.keys() <= allowed, "提交目录中有未登记文件，公共改动请单独提 PR")
    require("submission.json" in files, "缺少 submission.json")
    meta = json.loads(files["submission.json"])
    stage = meta["stage"]
    require(stage in STAGES, "仅接收 S1 到 S4，正式验收由维护者确认")
    require(meta["operator"] == op and meta["route"] in ("AscendNPU-IR", "OpenTileIR"), "算子或技术路线错误")
    require(meta["status"] in ("active", "review", "blocked"), "状态无效")
    for field in ("summary", "next", "owner", "blocker"):
        v = meta[field]
        require(isinstance(v, str) and len(v) <= 500 and (v.strip() or field == "blocker"), f"请填写 {field}")
    require(bool(meta["blocker"].strip()) == (meta["status"] == "blocked"), "blocked 必须与阻塞原因一致")
    require(files.get(code, b"").strip(), f"缺少 {code}")
    digest = hashlib.sha256(files[code]).hexdigest()
    require(meta["candidate_sha256"] == digest, "实现文件与 candidate_sha256 不一致")
    lesson = files.get("experience.md", b"").decode().strip()
    if stage == "candidate":
        require(lesson, "S4 缺少 experience.md，请补充优化原理、结果、局限与下一步")
        for label in ("优化原理", "实测结果", "局限与回退", "下一步"):
            require(re.search(r"(?m)^#+ " + label + r"\s*\n+[^#\s].+", lesson), f"经验中缺少有效章节 {label}")
        require(any(c in lesson for c in cases), "经验需引用实际 Case ID")
        require(files.get("candidate/README.md", b"").strip(), "缺少复现说明 candidate/README.md")
    rows = {}
    passed = tested = 0
    data = files.get("results.jsonl", b"")
    env = json.loads(files.get("environment.json", b"{}"))
    if stage != "migration" or data:
        require(data.strip(), "缺少逐例记录 results.jsonl")
        require(env, "缺少实测环境 environment.json")
        require(meta["results_sha256"] == hashlib.sha256(data).hexdigest(), "结果文件指纹不符")
        require(env["device"] and env["protocol"] and env["source_sha256"], "缺少环境及源码指纹")
        require(env.get("artifact_sha256", digest) == digest, "实测实现指纹与候选不一致")
    for raw in data.splitlines():
        r = json.loads(raw)
        cid = r["case_id"]
        require(r["op"] == op and cid in cases and cid not in rows, "用例重复或不在官方清单内")
        rows[cid] = r
        require(r["params"] == cases[cid]["params"], f"{cid} 输入、类型或参数不符")
        status = r["status"]
        if status in ("failed", "unmeasured", "skipped"):
            require(r.get("reason", "").strip() and not r.get("samples_ms"), f"{cid} 需写明原因并清空计时")
            continue
        require(status in ("verified", "measured"), f"{cid} 缺少有效测试状态")
        seed = int.from_bytes(hashlib.sha256(f"{op}::{cid}".encode()).digest()[:4], "little")
        require(seed == r["seed"], f"{cid} 输入种子不符")
        corr = r["correctness"]
        err = corr["max_abs_err"]
        require(corr["checked_outputs"] == corr["total_outputs"] == 1 and corr["unchecked_reason"] is None
                and number(err) and 0 <= err < .01, f"{cid} 缺少有效正确性记录")
        passed += 1
        if status == "verified":
            continue
        tested += 1
        ts = r["samples_ms"]
        require(len(ts) == repeats and all(number(x) and x > 0 for x in ts)
                and [v["latency_ms"] for v in r["records"]] == ts, f"{cid} 计时记录不匹配")
        latency = mean(ts)
        require(math.isclose(latency, r["latency_ms"]) and r["backend"], f"{cid} 耗时或执行路径错误")
        for key, qty in (("mbu", "declared_bytes"), ("mfu", "flops")):
            amount = cases[cid][qty]
            require(r[qty] == amount, f"{cid} 操作量或字节口径变化")
            pct = amount * 1e5 / (latency * PEAKS[key])
            require(math.isclose(pct, r[key + "_pct"], abs_tol=1e-6), f"{cid} {key.upper()} 无法复算")
            r[key + "_pct"] = pct
    if tested:
        require(env["metric"] == "mean_device_busy_union_ms" and env["flush_bytes"] == 1 << 30
                and env["warmup"] == warmup and env["repeats"] == repeats
                and all(env[k+"_peak"] == v for k, v in PEAKS.items()), "计时协议或硬件峰值不符")
        require(env["device"] == "Ascend950PR_9579" and env["tilelang"] == "0.1.15"
                and env["python"].startswith("3.12.9 ") and env["torch"] == "2.13.0+cpu"
                and env["torch_npu"] == "2.13.0.rc1" and env["cann"]["DRIVER"]
                and all(env["cann"][k] == "9.2.0" for k in ("CANN","RUNTIME","COMPILER","TOOLKIT","OPP")),
                "与本批 950PR 开发环境不符")
        require(sorted(env["selected"]) == sorted([op, c] for c in rows), "环境中的用例范围与结果不符")
    score = mean(r[metric.lower()+"_pct"] for r in rows.values()) if tested == len(cases) else None
    if stage == "optimization":
        require(tested, "S3 需要至少一例性能实测")
    if stage == "candidate":
        require(score is not None, "S4 要求完整且正确的全量测试")
        require(score >= target, "S4 未达到目标，优化中请使用 S3，豁免另行评审")
    row = {k: meta[k] for k in ("operator", "owner", "route", "stage", "status", "summary", "next", "blocker")}
    row.update(tested=tested, passed=passed, total=len(cases), metric=metric, target=target,
               score=score, evidence="development" if tested else "progress")
    return row, rows, lesson


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operator", choices=RULES)
    args = parser.parse_args()
    folder = Path("operators") / args.operator / "submission"
    files = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    try:
        print(json.dumps(check(args.operator, files)[0], ensure_ascii=False, indent=2))
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))

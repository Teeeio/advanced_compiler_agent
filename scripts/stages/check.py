"""Static review only. Submitted implementations are never imported or executed."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

from development_profiles import CASES, PROFILES
from precision_rules import PROTOCOL, REGISTRY, json_params

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "catalog.json").read_bytes())
# Frozen 2026-12-24 historical list. A missing or partial submission is still due.
BACKFILL = frozenset({
    "AddFwdOp", "CausalConv1dFwdOp", "DSADenseFwdOp", "FP8LightningIndexerFwdOp",
    "FusedMoEExpertsFwdOp", "FusedMoEFwdOp", "FusedMoESharedExpertFwdOp",
    "HadamardTransformFwdOp", "IndexedExpertMLPFwdOp", "MergeAttentionStatesFwdOp",
    "MinPMaskFwdOp", "MoEExpertMLPFwdOp", "MoEGroupedGemmFwdOp", "NSACompressedVarlenFwdOp",
    "PagedKVCacheGatherFwdOp", "RMSNormFwdOp", "RoPEFwdOp", "SSDChunkCouplingFwdOp",
    "SSDChunkCumsumFwdOp", "SSDChunkStateFwdOp", "SSDRecurrentFwdOp", "SamplingFromProbsFwdOp",
    "SharedExpertMLPFwdOp", "TopKSelectFwdOp",
})
ALIASES = {"DSADenseFwdOp": "DSADecodeWithKVCacheFwdOp", "FP8QuantPerTokenGroupFwdOp": "FP8QuantFwdOp"}
STAGES = ("migration", "correctness", "optimization", "candidate")
ROUTES = ("OpenTileIR", "AscendNPU-IR")
PEAKS = {"mbu": 1.6e12, "mfu": 378.4704e12}
FP8_INDEXER = "FP8LightningIndexerFwdOp"
MFU_CORRECTIONS = [dict(operator=FP8_INDEXER, commit="afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f",
                        metric="MFU", old_peak=PEAKS["mfu"], peak=756e12)]
# Match both the implementation and exact raw sample file from #181.
FP8_INDEXER_ARCHIVE = ("a11175965ea9925b3835991e6ca2bd695b1b2041c86c9856ecc89368c15a54d3",
                       "b0f89feb92a00d01488929ed04f21a56955fb0f3fc7218bf2ab0d5f8833bf38c")
AMAX_PAIRED = dict(PROFILES["AmaxFwdOp"]["protocol"], warmup=3, repeats=30,
                   orders=["forward", "reverse"], case_reduce="mean_of_order_scores")
SOURCES = {".py", ".cpp", ".cc", ".c", ".cce", ".mlir"}
AUX = {".h", ".hpp", ".td", ".inc", ".json", ".md"}
ENTRIES = {"AmaxFwdOp": "amax.py", "FusedMoEExpertsFwdOp": "fused_routed_expert.py",
           "FusedMoEFwdOp": "fused_moe.py"}
# These two published R35 pairs predate the separate artifact_sha256 field.
R35 = {
    "FusedMoEExpertsFwdOp": ("437abe2062c00e17d20e0289266ceaf31d733215a8daee0847829f94123a5fdf",
                             "26ca138437f7a7f10dc5c6bb71f44ae5d890f0d847f0c0842d8a232228891abf"),
    "FusedMoEFwdOp": ("5f7cdf593fd06a8e77a45a650e824c9deb5000c5d0a4fb3b78cf9e0224b62eea",
                      "191ca953ae6410a659f6818585b40a5041722322779a9b4af14fe33ba46242b0"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def active_case_set(op):
    return PROFILES.get(op, {}).get("id")


def active_case_source(op):
    if active_case_set(op) is not None:
        return "legacy_delivery"
    return "team_r35" if op in R35 else "team_manifest"


def development_peaks(op, case_set=None):
    peaks = PROFILES[op].get("peaks", PEAKS) if case_set is not None else PEAKS
    if op == FP8_INDEXER:
        return {**peaks, "mfu": MFU_CORRECTIONS[0]["peak"]}
    return peaks


def development_cases(op, case_set=None):
    if case_set is None:
        return CASES[op]
    require(case_set == active_case_set(op), f"{op} 的开发用例版本 {case_set} 未登记")
    return PROFILES[op]["cases"]


def require_current_case_set(op, submission):
    expected = active_case_set(op)
    require(submission.get("case_set") == expected,
            f"{op} 须在 submission.json 中声明 case_set={expected} 并按该版本取证；"
            "旧版本可用 --historical 查看")


def record(raw, name, line=None):
    location = f"{name} 第 {line} 行" if line else name

    # Keep the source location even for fields inside correctness, records or cann.
    class Record(dict):
        def __missing__(self, key):
            raise ValueError(f"{location} 缺少必填字段 {key}")

    try:
        value = json.loads(raw.decode("utf-8-sig"), object_hook=Record)
    except UnicodeDecodeError:
        raise ValueError(f"{location} 必须使用 UTF-8 编码") from None
    except json.JSONDecodeError as err:
        raise ValueError(f"{name} 第 {line or err.lineno} 行第 {err.colno} 列的 JSON 格式错误") from None
    require(isinstance(value, dict), f"{location} 必须是 JSON 对象")
    return value


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def seed_for(op, cid, case_set=None):
    if case_set is not None and (seed := PROFILES[op]["seed"]) is not None:
        return seed[cid] if isinstance(seed, dict) else seed
    name = ALIASES.get(op, op)
    return int.from_bytes(hashlib.sha256(f"{name}::{cid}".encode()).digest()[:4], "little")


def declared_bytes(case, row):
    if case["declared_bytes"] is not None:
        return case["declared_bytes"]
    params = case["params"]
    active = row.get("active_experts")
    k = params["top_k"]
    limit = min(params["w_gate_up"][0][0], params["hidden_states"][0][0] * k)
    require(type(active) is int and k <= active <= limit,
            f"{row.get('case_id', '')} 请提供真实的 active_experts，范围 {k} 到 {limit}".strip())
    return case["fixed_bytes"] + active * case["bytes_per_expert"]


def fingerprint(op, files):
    items = {}
    for name, raw in files.items():
        if name in {"submission.json", "environment.json", "results.jsonl", "experience.md"}:
            continue
        ext = Path(name).suffix
        require(name.startswith("candidate/") and ext in SOURCES | AUX,
                "提交目录中有未登记文件，公共改动请单独提 PR")
        require(b"\0" not in raw, "请只提交文本源码和复现材料")
        if ext != ".md":
            items[name] = hashlib.sha256(raw).hexdigest()
    require(any(Path(n).suffix in SOURCES and files[n].strip() for n in items),
            "请在 candidate/ 放入实际实现")
    if op in ENTRIES:
        require(files.get("candidate/" + ENTRIES[op], b"").strip(), f"缺少 candidate/{ENTRIES[op]}")
    if len(items) == 1:
        return next(iter(items.values()))
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(op, files):
    metric, target = RULES[op]["metric"], RULES[op]["target"]
    require("submission.json" in files, "缺少 submission.json")
    meta = record(files["submission.json"], "submission.json")
    case_set = meta.get("case_set")
    require("case_set" not in meta or isinstance(case_set, str) and case_set,
            "case_set 须为已登记的开发用例版本")
    cases = development_cases(op, case_set)
    profile = PROFILES[op] if case_set is not None else None
    peaks = development_peaks(op, case_set)
    protocol = profile["protocol"] if profile else None
    stage = meta["stage"]
    require(stage in STAGES, "仅接收 S1 到 S4，正式验收由维护者确认")
    require(meta["operator"] == op and meta["route"] in ROUTES, "算子或技术路线错误")
    require(meta["status"] in ("active", "review", "blocked"), "状态无效")
    for field in ("summary", "next", "owner", "blocker"):
        v = meta[field]
        require(isinstance(v, str) and len(v) <= 500 and (v.strip() or field == "blocker"), f"请填写 {field}")
    require(bool(meta["blocker"].strip()) == (meta["status"] == "blocked"), "blocked 必须与阻塞原因一致")
    digest = fingerprint(op, files)
    require(meta["candidate_sha256"] == digest, "实现与候选指纹不符，请在测试前执行 --seal")
    try:
        lesson = files.get("experience.md", b"").decode().strip()
    except UnicodeDecodeError:
        raise ValueError("experience.md 必须使用 UTF-8 编码") from None
    for name in ("experience.md", "candidate/README.md"):
        require("【待填】".encode() not in files.get(name, b""), f"{name} 仍有模板占位符，请填完或移除未用草稿")
    if stage == "candidate":
        require(lesson, "S4 缺少 experience.md，请补充优化原理、结果、局限与下一步")
        for label in ("优化原理", "实测结果", "局限与回退", "下一步"):
            require(re.search(r"(?m)^#+ " + label + r"\s*\n+[^#\s].+", lesson), f"经验中缺少有效章节 {label}")
        require(any(c in lesson for c in cases), "经验需引用实际 Case ID")
        require(files.get("candidate/README.md", b"").strip(), "缺少复现说明 candidate/README.md")
    rows = {}
    passed = tested = 0
    data = files.get("results.jsonl", b"")
    env = record(files.get("environment.json", b"{}"), "environment.json")
    result_digest = hashlib.sha256(data).hexdigest()
    fp8_archive = op == FP8_INDEXER and (digest, result_digest) == FP8_INDEXER_ARCHIVE
    recorded_peaks = PEAKS if fp8_archive else peaks
    paired = env.get("case_reduce") == AMAX_PAIRED["case_reduce"]
    if paired:
        require(op == "AmaxFwdOp" and case_set == "amax-a5-1217" and stage == "optimization",
                "正反序开发计分仅适用 AmaxFwdOp 的 amax-a5-1217 S3")
        protocol = AMAX_PAIRED
    if stage != "migration" or data or env:
        require(data.strip(), "缺少逐例记录 results.jsonl")
        require(env, "缺少实测环境 environment.json")
        require(meta["results_sha256"] == result_digest, "结果文件指纹不符")
        require(env["device"] and env["protocol"] and re.fullmatch("[0-9a-f]{64}", env["source_sha256"]),
                "缺少环境及源码指纹")
        if profile:
            require(env.get("case_set") == case_set, "environment.json 的 case_set 与提交不符")
            versions = [env[k] for k in ("tilelang", "python", "torch", "torch_npu")]
            versions.extend(env["cann"][k] for k in ("CANN", "RUNTIME", "COMPILER", "TOOLKIT", "OPP", "DRIVER"))
            require(env["device"] == "Ascend950PR_9579" and all(
                isinstance(v, str) and v.strip() and not re.search(r"[\\/\r\n]", v) for v in versions),
                "须记录 950PR 与软件版本，版本字段不可包含路径")
        legacy = (digest, result_digest) == R35.get(op) and "artifact_sha256" not in env
        require(legacy or env.get("artifact_sha256") == digest, "environment.json 缺少或不匹配实测 artifact_sha256")
    for line, raw in enumerate(data.splitlines(), 1):
        r = record(raw, "results.jsonl", line)
        cid = r["case_id"]
        require(r["op"] == op and isinstance(cid, str) and cid in cases,
                f"results.jsonl 第 {line} 行的 op 或 case_id 不在清单内")
        require(cid not in rows, f"{cid} 用例重复")
        rows[cid] = r
        case = cases[cid]
        require(isinstance(r["params"], dict) and json_params(r["params"]) == case["params"], f"{cid} 输入、类型或参数不符")
        status = r["status"]
        if status in ("failed", "unmeasured", "skipped"):
            require(r.get("reason", "").strip() and not r.get("samples_ms"), f"{cid} 需写明原因并清空计时")
            continue
        require(status in ("verified", "measured"), f"{cid} 缺少有效测试状态")
        require((not profile or type(r["seed"]) is int) and seed_for(op, cid, case_set) == r["seed"],
                f"{cid} 输入种子不符")
        corr = r["correctness"]
        err = corr["max_abs_err"]
        require(type(corr["checked_outputs"]) is int and corr["checked_outputs"] == corr["total_outputs"]
                == len(case["outputs"]) > 0 and not corr["unchecked_reason"]
                and (err is None or number(err) and err >= 0), f"{cid} Verify 未覆盖全部输出或缺少正确性记录")
        passed += 1
        if status == "verified":
            continue
        tested += 1
        ts = r["samples_ms"]
        repeats = protocol["repeats"] if protocol else env["repeats"]
        if isinstance(repeats, dict) and profile:
            repeats = repeats[cid]
        require(len(ts) == repeats and ts and all(number(x) and x > 0 for x in ts)
                and [v["latency_ms"] for v in r["records"]] == ts, f"{cid} 计时记录不匹配")
        mode = protocol["case_reduce"] if protocol else "mean"
        if paired:
            require([v.get("order") for v in r["records"]] ==
                    [order for order in protocol["orders"] for _ in range(15)],
                    f"{cid} 正反序样本顺序不符")
            latency = mean(ts)
            order_ms = mean(ts[:15]), mean(ts[15:])
        elif mode == "median_of_round_medians":
            rounds = protocol["rounds"]
            per_round, remainder = divmod(repeats, rounds)
            require(not remainder and per_round > 0, f"{cid} 采样次数不能按登记轮数分组")
            latency = median(median(ts[start:start + per_round]) for start in range(0, repeats, per_round))
        else:
            latency = {"mean": mean, "median": median}[mode](ts)
        require(math.isclose(latency, r["latency_ms"]) and r["backend"], f"{cid} 耗时或执行路径错误")
        for key, qty in (("mbu", "declared_bytes"), ("mfu", "flops")):
            amount = declared_bytes(case, r) if key == "mbu" else case[qty]
            require(r[qty] == amount, f"{cid} 操作量或字节口径变化")
            if paired:
                pct = mean(amount * 1e5 / (ms * peaks[key]) for ms in order_ms)
            else:
                pct = amount * 1e5 / (latency * peaks[key])
            label = "正反序指标" if paired else key.upper()
            recorded_pct = pct * peaks[key] / recorded_peaks[key] if fp8_archive else pct
            require(math.isclose(recorded_pct, r[key + "_pct"], abs_tol=1e-6), f"{cid} {label} 无法复算")
            r[key + "_pct"] = pct
    if paired:
        require(tested == len(cases), "正反序开发计分须完整实测五例")
    if tested and protocol:
        require(all(env.get(k) == v for k, v in protocol.items())
                and all(env[k + "_peak"] == v for k, v in peaks.items()), "开发用例版本的计时协议或硬件峰值不符")
    if tested and not profile:
        samples = env["warmup"], env["repeats"]
        require(env["metric"] == "mean_device_busy_union_ms" and env["flush_bytes"] == 1 << 30
                and (samples == (3, 15) or op in R35 and samples == (2, 5))
                and all(env[k+"_peak"] == v for k, v in recorded_peaks.items()), "计时协议或硬件峰值不符")
        require(env["device"] == "Ascend950PR_9579" and env["tilelang"] == "0.1.15"
                and env["python"].startswith("3.12.9 ") and env["torch"] == "2.13.0+cpu"
                and env["torch_npu"] == "2.13.0.rc1" and env["cann"]["DRIVER"]
                and all(env["cann"][k] == "9.2.0" for k in ("CANN","RUNTIME","COMPILER","TOOLKIT","OPP")),
                "与本批 950PR 开发环境不符")
    if rows:
        require(sorted(env["selected"]) == sorted([op, c] for c in rows), "环境中的用例范围与结果不符")
    score = mean(r[metric.lower()+"_pct"] for r in rows.values()) if tested == len(cases) else None
    if stage == "correctness":
        require(passed or any(r["status"] == "failed" for r in rows.values()), "S2 至少需要一条正确性结果或失败记录")
    if stage == "optimization":
        require(tested, "S3 需要至少一例性能实测")
    if stage == "candidate":
        require(score is not None, f"S4 要求完整且正确的全量测试，已测 {tested}/{len(cases)} 例")
        if not fp8_archive:
            require(score >= target, f"S4 未达到目标，平均 {metric} {score:.3f}%，目标 {target:g}%")
    row = {k: meta[k] for k in ("operator", "owner", "route", "stage", "status", "summary", "next", "blocker")}
    row.update(tested=tested, passed=passed, total=len(cases), metric=metric, target=target,
               score=score, evidence="development" if tested else "progress")
    if case_set is not None:
        row["case_set"] = case_set
    if op == FP8_INDEXER and tested:
        row["mfu_peak"] = peaks["mfu"]
    if fp8_archive:
        correction = MFU_CORRECTIONS[0]
        original_score = score * correction["peak"] / correction["old_peak"]
        row.update(stage="optimization" if score < target else stage,
                   summary=f"保留 #181 的 18 例正确性与原始计时，按 FP8 Cube 标称峰值复算，平均 MFU {score:.3f}%。",
                   mfu_correction={**correction, "original_score": original_score})
    if paired:
        row["case_reduce"] = protocol["case_reduce"]
    return row, rows, lesson

def passing_score(op, previous):
    if previous:
        prior = check(op, previous)[0]
        if prior["score"] is not None and prior["score"] >= prior["target"]:
            return prior["score"]
    return None


def check_merge(row, baseline, *, previous_case_set=None):
    # Only new PRs are gated. Publishing old snapshots must remain possible.
    if baseline is not None:
        require(row["stage"] == "candidate", "团队已有达标版本，替换时必须提交 S4")
        if row.get("case_set") == previous_case_set:
            score = row["score"]
            require(score >= baseline, f"平均 {row['metric']} 回退，基线 {baseline:.6f}%，本次 {score:.6f}%")
    elif row["operator"] in BACKFILL:
        require(row["stage"] == "candidate", "原 24 项达标成果补交需要 S4")


def write_templates(op):
    case_set = active_case_set(op)
    root = Path("reports/local") / op
    if case_set is not None:
        root /= case_set
    (root / "candidate").mkdir(parents=True, exist_ok=True)
    for name in ("experience.md", "candidate/README.md", "environment.json"):
        if not (root / name).exists():
            template = (HERE / "templates" / name).read_bytes()
            if name == "environment.json" and (case_set is not None or op == FP8_INDEXER):
                env = json.loads(template)
                if case_set is not None:
                    env.update(PROFILES[op]["protocol"], case_set=case_set)
                env.update({k + "_peak": v for k, v in development_peaks(op, case_set).items()})
                template = (json.dumps(env, ensure_ascii=False, indent=2) + "\n").encode()
            (root / name).write_bytes(template)
    path = root / "results.jsonl"
    if not path.exists():
        with path.open("x", encoding="utf8", newline="\n") as out:
            for cid, case in development_cases(op, case_set).items():
                row = dict(op=op, case_id=cid, params=case["params"], seed=seed_for(op, cid, case_set),
                           status="unmeasured", reason="", backend="",
                           correctness=dict(checked_outputs=None, total_outputs=None,
                                            unchecked_reason=None, max_abs_err=None),
                           samples_ms=[], records=[], latency_ms=None, flops=case["flops"],
                           declared_bytes=case["declared_bytes"], mbu_pct=None, mfu_pct=None)
                if case["declared_bytes"] is None:
                    row["active_experts"] = None
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)
    print(f"配套草稿在 {root}，已有文件保留。按阶段填写后再放入 submission/，不要提交草稿目录。")


def main():
    parser = argparse.ArgumentParser(description="查看算子规则，准备或审核单个算子的提交。")
    parser.add_argument("operator", nargs="?", choices=RULES, metavar="OP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="列出全部算子、原登记人、主指标和目标")
    mode.add_argument("--describe", action="store_true", help="查看用例与审核规则")
    mode.add_argument("--init", action="store_true", help="初始化首份提交，不覆盖旧文件")
    mode.add_argument("--templates", action="store_true", help="仅在 reports/local/ 下补齐本地草稿")
    mode.add_argument("--preview", action="store_true", help="通过自检后预览逐例报告并在 reports/local/ 生成图表和报告")
    mode.add_argument("--base", metavar="REF", help="与已拉取的团队分支比较，检查 S4 补交及性能回退")
    mode.add_argument("--seal", action="store_true", help="计算候选与逐例文件指纹并检查材料，提交前另用 --base 比较")
    parser.add_argument("--case", help="与 --describe 同用，仅列一个用例")
    parser.add_argument("--owner")
    parser.add_argument("--pr-body", type=Path, help="读取本地 PR 正文并检查问题反馈，可与 --base 同用")
    parser.add_argument("--route", choices=ROUTES, default="OpenTileIR")
    parser.add_argument("--historical", action="store_true", help="查看或复核历史版本，不能作为新提交检查")
    args = parser.parse_args()
    if args.pr_body and (args.list or args.init or args.describe or args.templates):
        parser.error("--pr-body 只能在核验提交材料时使用")
    if args.historical and (args.init or args.templates or args.seal or args.base or args.pr_body):
        parser.error("--historical 仅用于查看或复核历史版本")
    if args.list:
        for op, rule in RULES.items():
            case_set = None if args.historical else active_case_set(op)
            print(f"{op}\t{rule['owner']}\t{rule['metric']} ≥ {rule['target']}%\t"
                  f"{len(development_cases(op, case_set))} 例")
        return
    op = args.operator
    if not op or args.case and not args.describe:
        parser.error("请指定算子名或 --list。--case 需要配合 --describe。")
    folder = Path("operators") / op / "submission"
    try:
        if args.describe:
            case_set = None if args.historical else active_case_set(op)
            cases = development_cases(op, case_set)
            require(not args.case or args.case in cases, "用例 ID 不在该算子的清单内")
            selected = active_case_set(op)
            info = dict(operator=op, runner_op=ALIASES.get(op, op), **RULES[op], total=len(cases), entry=ENTRIES.get(op),
                        historical_backfill=op in BACKFILL,
                        case_source="historical_team_manifest" if args.historical else active_case_source(op),
                        acceptance=dict(guide="docs/acceptance/README.md", version=PROTOCOL,
                                        case_set=selected, total=len(development_cases(op, selected)),
                                        metric=RULES[op]["metric"], target_pct=RULES[op]["target"],
                                        aggregation="equal_weight_by_case", performance="median_after_warmup",
                                        min_samples=3, precision="tileops_all_outputs_3_of_3",
                                        rule=REGISTRY["operators"][op], gpu_reference_required=True,
                                        template=f"python -B scripts/validation/acceptance.py {op} --template"),
                        case_scope="shared_by_development_and_acceptance",
                        protocols_scope="development_only",
                        stages=STAGES, protocols=[[3, 15]] + ([[2, 5]] if op in R35 else []),
                         peaks=development_peaks(op, case_set),
                         cases={cid: dict(c, seed=seed_for(op, cid, case_set)) for cid, c in cases.items()
                                           if not args.case or cid == args.case})
            if case_set is not None:
                profile = PROFILES[op]
                info.update(case_set=case_set, development_protocol=profile["protocol"])
                if op == "AmaxFwdOp" and case_set == "amax-a5-1217":
                    info["optional_s3_protocol"] = AMAX_PAIRED
                del info["protocols"]
            print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
            return
        path = folder / "submission.json"
        if args.templates:
            require(folder.parent.is_dir(), "请在仓库根目录运行")
            write_templates(op)
            return
        if args.init:
            require(args.owner and args.owner.strip(), "请用 --owner 指定实际负责人")
            require(folder.parent.is_dir(), "请在仓库根目录运行")
            require(not folder.exists(), "已有提交目录，请在原版本更新，不重复初始化")
            (folder / "candidate").mkdir(parents=True)
            meta = dict(operator=op, owner=args.owner, route=args.route, stage="migration",
                        status="active", summary="", next="", blocker="", candidate_sha256="")
            if (case_set := active_case_set(op)) is not None:
                meta["case_set"] = case_set
            path.write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")
            print(f"已创建 {path}。填写 summary 和 next，加入 candidate/ 实现，再执行 --seal。")
            write_templates(op)
            return
        require(not folder.is_symlink(), "提交目录不可使用符号链接")
        files = {}
        for p in folder.rglob("*"):
            require(not p.is_symlink(), "提交目录不可使用符号链接")
            if p.is_file():
                files[p.relative_to(folder).as_posix()] = p.read_bytes()
        if not args.historical and "submission.json" in files:
            require_current_case_set(op, record(files["submission.json"], "submission.json"))
        if args.seal:
            meta = record(files["submission.json"], "submission.json")
            meta["candidate_sha256"] = fingerprint(op, files)
            if "results.jsonl" in files:
                meta["results_sha256"] = hashlib.sha256(files["results.jsonl"]).hexdigest()
            else:
                meta.pop("results_sha256", None)
            files["submission.json"] = (json.dumps(meta, ensure_ascii=False, indent=2)+"\n").encode()
            path.write_bytes(files["submission.json"])
            print("candidate_sha256", meta["candidate_sha256"])
        row, results, lesson = check(op, files)
        cases = development_cases(op, row.get("case_set"))
        if args.base:
            from ci import check_update, git, snapshots
            rev = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").decode().strip()
            previous = snapshots(rev, [op])[op]
            check_update(row, files, previous)
        if args.pr_body:
            from problems import review_problems
            try:
                body = args.pr_body.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError):
                parser.error("请提供可读取的 UTF-8 PR 正文文件")
            review_problems(body, row, results, cases)
        if args.preview or args.pr_body:
            from report import operator_report
            from visual import overview_svg
            output = Path("reports/local") / op
            output.mkdir(parents=True, exist_ok=True)
            report = operator_report(row, cases, results, lesson)
            (output / "overview.svg").write_text(overview_svg(row, results), encoding="utf8")
            (output / "report.md").write_text(report, encoding="utf8")
            print(f"已生成 {output}/report.md 和 overview.svg", file=sys.stderr)
        if args.preview:
            print(report, end="")
        else:
            print(json.dumps(row, ensure_ascii=False, indent=2))
    except subprocess.CalledProcessError:
        parser.error("无法读取基线，请在仓库根目录拉取团队仓 team 后指定 --base FETCH_HEAD")
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(f"{op} 检查失败，缺失字段 {exc}" if isinstance(exc, KeyError) else str(exc))


if __name__ == "__main__":
    main()

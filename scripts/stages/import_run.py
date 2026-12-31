"""Import one operator and one implementation from an official Ascend run. No kernels run here."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from check import ALIASES, CASES, declared_bytes, development_cases, development_peaks, seed_for
from development_profiles import PROFILES
from precision_rules import json_params


def convert(op, run, tag, artifact):
    if not re.fullmatch("[a-z][a-z0-9-]*", tag) or tag == "reference":
        raise ValueError("指定实际实现的 tag，不能提交 reference")
    if not re.fullmatch("[0-9a-f]{64}", artifact):
        raise ValueError("需要测试时记录的实现 SHA-256")
    raw = json.loads((run / "environment.json").read_bytes())
    receipt = json.loads((run / "receipt.json").read_bytes())
    summary = receipt["result"]
    verify_only = raw["verify_only"]
    runner_op = ALIASES.get(op, op)
    if runner_op not in raw["ops"] or type(verify_only) is not bool or verify_only != summary["verify_only"]:
        raise ValueError("算子或验证模式与官方记录不符")
    valid = (receipt["status"] == summary["status"] == "passed" and receipt["guard_exit_code"] == 0
             and summary["source_changed"] is False and summary["failed"] == 0)
    versions = {k: raw[k] for k in ("device", "tilelang", "python", "torch", "torch_npu")}
    cann = {k: raw["cann_components"][k] for k in ("CANN", "RUNTIME", "COMPILER", "TOOLKIT", "OPP", "DRIVER")}
    if any(not isinstance(v, str) or not v or re.search(r"[\\/\r\n]", v)
           for v in (*versions.values(), *cann.values())):
        raise ValueError("版本字段缺失、包含路径或查询失败，请检查实测环境")
    env = dict(versions, cann=cann, artifact_sha256=artifact, tag=tag, runner_op=runner_op,
               source_sha256=hashlib.sha256((run / "sources.json").read_bytes()).hexdigest(),
               protocol="verify-only" if valid and verify_only else "invalid-run",
               selected=[])
    profile = PROFILES.get(op)
    case_set = profile["id"] if profile else None
    if profile:
        env["case_set"] = case_set
        supported = dict(metric="mean_device_busy_union_ms", warmup=3, repeats=15,
                         flush_bytes=1 << 30, case_reduce="mean")
        if valid and not verify_only and profile["protocol"] != supported:
            raise ValueError(f"{op} 当前开发用例为 {case_set}。计时协议不同，请用 check.py {op} --describe 核对。")
    cases = development_cases(op, case_set)
    peaks = development_peaks(op, case_set)
    rows = {}
    lines = (run / "results.jsonl").read_bytes().splitlines()
    if len(lines) != summary["passed"] + summary["failed"]:
        raise ValueError("原始结果条数与运行回执不符")
    for line in lines:
        src = json.loads(line)
        if src["op"] != runner_op:
            continue
        cid = src["case_id"]
        params = json_params(src["params"])
        if cid in rows or cid not in cases or params != cases[cid]["params"]:
            raise ValueError("用例重复、未登记或参数不匹配")
        seed = seed_for(op, cid, case_set)
        if src["seed"] != seed:
            raise ValueError(f"{cid} 输入种子错误")
        status = src["status"]
        env["selected"].append([op, cid])
        row = rows[cid] = dict(op=op, case_id=cid, params=params, seed=seed, status=status, backend=tag)
        if status == "failed":
            if valid:
                raise ValueError(f"{cid} 失败记录与成功回执矛盾")
            row["reason"] = "官方 runner 运行失败，请在本地核对原始日志"
            continue
        if not valid:
            row.update(status="unmeasured", reason="本次运行回执未通过，已排除全部成绩")
            continue
        if status != ("verified" if verify_only else "measured") or tag not in src["implementations"]:
            raise ValueError(f"{cid} 状态或指定实现 {tag} 缺失")
        impl = src["implementations"][tag]
        corr = impl["correctness"]
        err = corr["max_abs_err"]
        if (impl.get("status", status) != status or impl.get("error") or corr["unchecked_reason"] is not None
                or type(corr["checked_outputs"]) is not int
                or not corr["checked_outputs"] == corr["total_outputs"] == len(cases[cid]["outputs"]) > 0
                or (err is not None and (not math.isfinite(err) or err < 0))):
            raise ValueError(f"{cid} 指定实现 {tag} 未通过完整验证")
        row["correctness"] = {k: corr[k] for k in ("checked_outputs", "total_outputs", "max_abs_err", "unchecked_reason")}
        if verify_only:
            continue
        m = impl["measurement"]
        if (m.get("status", "measured") != "measured" or m.get("error") or
                (m["protocol"], m["metric"], m["warmup"], m["repeats"], m["flush_bytes"]) !=
                ("ascend950-profiler-locked-v1", "mean_device_busy_union_ms", 3, 15, 1 << 30)):
            raise ValueError(f"{cid} 非官方 3/15 计时协议")
        env.update({k: m[k] for k in ("protocol", "metric", "warmup", "repeats", "flush_bytes")})
        if profile:
            env["case_reduce"] = "mean"
        values = m["samples_ms"]
        if (len(values) != m["repeats"] or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)
                or [r["latency_ms"] for r in m["records"]] != values or not math.isclose(mean(values), m["latency_ms"])):
            raise ValueError(f"{cid} 计时样本或均值不符")
        row.update(latency_ms=m["latency_ms"], samples_ms=values,
                   records=[{"latency_ms": r["latency_ms"]} for r in m["records"]])
        records = (src, impl, m)
        if cases[cid]["declared_bytes"] is None:
            counts = [r["active_experts"] for part in records for r in
                      (part, part.get("roofline_data_terms", {})) if "active_experts" in r]
            if not counts or any(n != counts[0] for n in counts):
                raise ValueError(f"{cid} 需要本次路由的 active_experts，请从真实记录手工转换")
            row["active_experts"] = counts[0]
        for metric, key in (("mfu", "flops"), ("mbu", "declared_bytes")):
            amount = declared_bytes(cases[cid], row) if key == "declared_bytes" else cases[cid][key]
            names = ("declared_bytes", "bytes") if metric == "mbu" else ("flops",)
            if any(d[k] != amount for d in records for k in names if k in d):
                raise ValueError(f"{cid} 的 {key} 与冻结值不符")
            env[metric + "_peak"] = peaks[metric]
            row[key] = amount
            row[metric + "_pct"] = None if amount is None else amount * 1e5 / (row["latency_ms"] * peaks[metric])
    if not rows:
        raise ValueError("该算子没有实测或失败记录")
    return env, list(rows.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", choices=CASES)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--artifact-sha256", required=True)
    parser.add_argument("--replace", action="store_true", help="替换当前提交中的两份测量文件")
    args = parser.parse_args(argv)
    folder = Path("operators") / args.operator / "submission"
    target, results = folder / "environment.json", folder / "results.jsonl"
    if args.run_dir.resolve() == folder.resolve() or not (folder.parent / "MANIFEST.yaml").is_file():
        parser.error("请从仓库根目录运行，原始运行目录须独立于提交目录")
    if not args.replace and (target.exists() or results.exists()):
        parser.error("已有测量文件，请确认保留旧版后再使用 --replace")
    try:
        env, rows = convert(args.operator, args.run_dir, args.tag, args.artifact_sha256.lower())
        payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode()
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    folder.mkdir(exist_ok=True)
    target.write_bytes((json.dumps(env, ensure_ascii=False, indent=2) + "\n").encode())
    results.write_bytes(payload)
    print(f"{args.operator} · {args.tag} · {env['protocol']} · {len(rows)} 条")
    print("results_sha256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()

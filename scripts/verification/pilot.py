"""GitHub → vetted NPU jobs → machine ledger and scoped, searchable facts."""
import argparse
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from runner import CASES, compatible_versions, idle
from study import control

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
REPO = "Teeeio/advanced_compiler_agent"
DEVICE = "Ascend910B2C"
PROTOCOL = "event-abba-v1"


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def github(path):
    req = Request(f"https://api.github.com/repos/{REPO}/pulls{path}",
                  headers={"User-Agent": "tilelang-verification", "Accept": "application/vnd.github+json"})
    with urlopen(req, timeout=15) as response:
        if response.headers.get("Link") and 'rel="next"' in response.headers["Link"]:
            raise RuntimeError("incomplete pull request list")
        return json.load(response)


def read_request(op, files):
    """Accept only complete text additions. No checkout, imports, PR commands or dependency installation."""
    if len(files) != 3:
        raise ValueError("仅允许新增一份请求、一个实现文件和一份候选经验")
    docs = {}
    for f in files:
        lines = f.get("patch", "").split("\n")[1:]
        if (f["status"] != "added" or not lines or not all(s.startswith("+") for s in lines)
                or len(lines) != f["additions"]):
            raise ValueError("只接收新增的小型 LF 文本文件")
        data = "".join(s[1:] + "\n" for s in lines)
        raw = data.encode()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != f["sha"]:
            raise ValueError("文件不完整或换行不一致")
        docs[f["filename"]] = data
    return validate(op, docs)


def validate(op, docs):
    root = Path(next(iter(docs))).parent.as_posix()
    if not re.fullmatch(rf"operators/{op}/experiments/[a-zA-Z0-9_-]+", root):
        raise ValueError("实验路径不符合试点约定")
    expected = {root + "/" + name for name in ("candidate.py", "experience.yaml", "request.json")}
    if docs.keys() != expected:
        raise ValueError("需要 candidate.py、experience.yaml、request.json")
    src = docs[root + "/candidate.py"]
    sha = hashlib.sha256(src.encode()).hexdigest()
    if sha != CATALOG[op]["sha256"]:
        raise ValueError("实现未进入可信目录，禁止执行")
    if json.loads(docs[root + "/request.json"]) != dict(op=op, case=CASES[op], device=DEVICE,
                                                         protocol=PROTOCOL, sha256=sha):
        raise ValueError("设备、用例、协议或源码摘要不一致")
    exp = json.loads(docs[root + "/experience.yaml"])
    fields = {"hypothesis", "action", "scope", "observation", "risks", "next_test"}
    if (not isinstance(exp, dict) or exp.get("status") != "pending_validation"
            or not all(isinstance(exp.get(k), str) and exp[k].strip() for k in fields)):
        raise ValueError("经验须为待复验状态并提供适用范围、风险与下一步")
    return src


def refresh(state, jobs, allowed, now):
    current = set()
    pulls = github("?state=open&per_page=100")
    for p in pulls:
        head = p["head"]
        op = next((o for o in CASES if head["ref"].startswith(f"feat/op-{o}-")), None)
        if (not op or p["draft"] or p["user"]["id"] not in allowed or p["base"]["ref"] != "team"
                or (head.get("repo") or {}).get("full_name") != REPO):
            continue
        number, sha = p["number"], head["sha"]
        key = f"pr{number}-{sha}-{CASES[op]}-{PROTOCOL}"
        current.add(key)
        if (key in jobs and jobs[key]["status"] != "superseded"
                and jobs[key]["sha256"] == CATALOG[op]["sha256"]):
            continue
        job = dict(id=key, pr=number, head=sha, op=op, case=CASES[op], author=p["user"]["login"],
                   sha256=CATALOG[op]["sha256"], environment=DEVICE, protocol=PROTOCOL,
                   status="queued", reason="等待空闲的单卡工作节点", updated=now,
                   baseline_us=None, candidate_us=None, baseline_samples=[], candidate_samples=[],
                   cpu_check="not_run", kb_status="pending_validation", fact_id=None)
        try:
            source = read_request(op, github(f"/{number}/files"))
        except ValueError as exc:
            job.update(status="blocked", reason=str(exc)[:160])
        else:
            # The files endpoint follows the mutable PR tip. Bind the inspected files to this SHA.
            if github(f"/{number}")["head"]["sha"] != sha:
                continue
            (state / "sources" / job["sha256"]).write_bytes(source.encode())
        jobs[key] = job
    for k, j in jobs.items():
        if k not in current and j["status"] != "superseded":
            if j["status"] == "verified" and j["sha256"] == CATALOG[j["op"]]["sha256"]:
                if j.get("merged"):
                    continue
                pr = github(f"/{j['pr']}")
                if (pr.get("merged") and pr["base"]["ref"] == "team" and pr["head"]["sha"] == j["head"]
                        and pr["user"]["id"] in allowed):
                    j["merged"] = True
                    continue
            j.update(status="superseded", reason="已更新、关闭或不再满足准入条件", updated=now,
                     kb_status="rejected", fact_id=None)
    return {f"/{p['number']}": p for p in pulls}


def consume(jobs, report, now):
    if report["device"] != DEVICE:
        raise ValueError("unexpected device")
    env = report["environment"]
    versions = dict(token.split("=", 1) for token in env.split() if "=" in token)
    compatible = compatible_versions(*(versions.get(pkg) for pkg in ("torch", "torch_npu", "tilelang", "CANN")))
    for row in report["results"]:
        j = jobs.get(row["id"])
        if not j or j["status"] not in ("queued", "running"):
            continue
        if (row["head"], row["sha256"]) != (j["head"], j["sha256"]):
            continue
        j.update(updated=now, environment=DEVICE + " " + env, status="failed",
                 kb_status="rejected", reason="复验失败或样本无效，详见受控原始记录")
        check = row["cpu_check"]
        if check in ("passed", "failed", "not_run"):
            j["cpu_check"] = check
        a, b = row["baseline_samples"], row["candidate_samples"]
        if (row["error"] != "" or check != "passed" or not compatible
                or not all(s in env.split() for s in ("x86_64", "devices=1", "seed=75", "NPU-Event-us",
                                                        "warmup=3", "ABBAx3", "calls=10"))
                or not all(isinstance(arr, list) and len(arr) == 6 and
                           all(type(v) in (float, int) and 0 < v < 1e9 and math.isfinite(v) for v in arr)
                           for arr in (a, b))):
            continue
        change = "耗时下降，可安排复测" if median(b) < median(a) else "耗时未下降，保留反例"
        j.update(baseline_samples=a, candidate_samples=b, baseline_us=median(a), candidate_us=median(b),
                 status="verified", kb_status="published", fact_id="measurement-" + j["id"],
                 reason=change + "。仅限 910B2C，950PR 达标和豁免待人工确认")


def publish(jobs, approved_methods):
    facts, groups = [], {}
    for j in jobs.values():
        if j["status"] != "verified":
            continue
        cfg = CATALOG[j["op"]]
        scope = f'{DEVICE} {cfg["scope"]} {PROTOCOL} seed=75'
        fact = dict(id=j["fact_id"], kind="measurement", status="published", device=DEVICE,
                    op=j["op"], case=j["case"], scope=scope, pr=j["pr"], head=j["head"], run_id=j["id"],
                    statement=(f'{cfg["change"]}。本次 CPU 对照通过，NPU Event 耗时中位数 '
                               f'{j["baseline_us"]:.4f} → {j["candidate_us"]:.4f} µs。仅为单次观测。'))
        facts.append(fact)
        # Only maintainers assign a shared single-change method, never PR prose.
        method = cfg["method"]
        if method in approved_methods and "CANN=unknown" not in j["environment"]:
            groups.setdefault(method, []).append((j, fact))
    for method, rows in groups.items():
        if len({(j["op"], j["case"]) for j, _ in rows}) < 2:
            continue
        if not all(all(b < a for a, b in zip(j["baseline_samples"], j["candidate_samples"]))
                   for j, _ in rows):
            continue
        for j, f in rows:
            facts.append(dict(f, kind="strategy", id="strategy-" + j["id"],
                              statement=approved_methods[method], evidence=[v["id"] for v, _ in rows]))
    return facts


def sync(state, cfg=None):
    if cfg is None:
        cfg = json.loads((state / "trusted.json").read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc).isoformat()
    (state / "sources").mkdir(exist_ok=True)
    (state / "archive").mkdir(exist_ok=True)
    path = state / "verification.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old = previous.get("jobs", [])
    jobs = {j["id"]: j for j in old if j["protocol"] != control.PROTOCOL}
    studies = {j["id"]: j for j in old if j["protocol"] == control.PROTOCOL}
    pulls = refresh(state, jobs, cfg["authors"], now)
    control.refresh(state, studies, cfg["authors"], now, lambda path: pulls.get(path) or github(path))
    running = set()
    for name in ("worker.json", "claimed.json"):
        ticket = state / name
        if ticket.exists():
            lease = json.loads(ticket.read_text())
            if lease["expires"] <= time.time() * 1000:
                ticket.unlink(missing_ok=True)
            elif name == "claimed.json":
                running.update(j["id"] for j in lease["jobs"])
    files = list((state / "inbox").glob("*.json"))
    for file in files:
        report = json.loads(file.read_text(encoding="utf-8"))
        consume(jobs, report, now)
        control.consume(studies, report, now)
    for j in (*jobs.values(), *studies.values()):
        if j["id"] in running and j["status"] == "queued":
            j.update(status="running", reason="工作节点已领取", updated=now)
        elif j["status"] == "running" and j["id"] not in running:
            j.update(status="queued", reason="未收到结果，等待重新领取", updated=now)
    facts = publish(jobs, cfg.get("methods", {})) + control.publish(studies)
    waiting = [j for j in studies.values() if j["module"] == "rms_transfer"
               and j["status"] in ("queued", "blocked")]
    if waiting:
        from study import rms_transfer
        # Require a prior publication and recheck the current PR and any new repeat veto.
        active = {f["id"]: f for f in facts if f["kind"] == "strategy"}
        strategies = [f for f in previous.get("facts", ()) if active.get(f["id"]) == f]
        for job in waiting:
            key = rms_transfer.guide(job, strategies, studies)
            if key:
                job.update(status="queued", guided_by=key, reason="已检索同精度双形状回写策略，待独立验证")
            else:
                job.pop("guided_by", None)
                job.update(status="blocked", reason="缺少同版本、同精度的已发布回写策略")
    jobs.update(studies)
    write(path, dict(jobs=list(jobs.values()), facts=facts))
    for file in files:
        file.replace(state / "archive" / file.name)
    print("jobs", len(jobs), "published", len(facts))
    return jobs


def prepare(state, jobs, endpoint):
    if not endpoint.startswith("https://"):
        raise ValueError("HTTPS required")
    if any((state / name).exists() for name in ("worker.json", "claimed.json")):
        raise RuntimeError("a lease is still active")
    fields = ("id", "head", "sha256", "module", "case", "calls", "profile", "experiment_sha")
    # On the worker wire, repeat requests a seed-389 audit. Only the ledger marks actual reruns.
    studies = []
    for j in jobs.values():
        if j["status"] == "queued" and j["protocol"] == control.PROTOCOL:
            item = {k: j[k] for k in fields}
            if j.get("repeat") or j.get("postcheck"):
                item["repeat"] = True
            studies.append(item)
    if studies:
        group = control.LONG_GROUP.get(studies[0]["module"])
        studies = [j for j in studies if j["experiment_sha"] == studies[0]["experiment_sha"]
                   and control.LONG_GROUP.get(j["module"]) == group]
        studies = studies[:control.LEASE_LIMIT.get(studies[0]["module"])]
        token = secrets.token_hex(32)
        script = control.prepare(studies, endpoint, token)
        write(state / "worker.json", dict(token=token, expires=int(time.time() + 1800) * 1000,
                                          device=DEVICE, jobs=studies, protocol=control.PROTOCOL))
        return script
    batch = []
    for j in jobs.values():
        if j["status"] == "queued":
            item = {k: j[k] for k in ("id", "op", "case", "head", "sha256")}
            item["source"] = (state / "sources" / j["sha256"]).read_text(encoding="utf-8")
            batch.append(item)
    if not batch:
        raise RuntimeError("no queued jobs")
    token = secrets.token_hex(32)
    write(state / "worker.json", dict(token=token, expires=int(time.time() + 900) * 1000,
                                      device=DEVICE, jobs=batch))
    # Only send a short-lived claim. This file never contains a ledger or GitHub credential.
    client = (HERE / "runner.py").read_text(encoding="utf-8") + "\n" + (HERE / "client.py").read_text(encoding="utf-8")
    manifest = [{k: v for k, v in j.items() if k != "source"} for j in batch]
    client += f"\nendpoint = {endpoint!r}\nticket = {token!r}\nmanifest = {manifest!r}\nwork()\n"
    print("prepared", len(batch), "jobs for 15 minutes")
    return client


def dispatch(state, jobs, worker):
    """A pre-enrolled, dedicated SSH host only. Never provision or start a paid instance."""
    if not any(j["status"] == "queued" for j in jobs.values()):
        return
    if any((state / name).exists() for name in ("worker.json", "claimed.json")):
        return
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
           "--", worker["host"]]
    if not idle(subprocess.check_output([*ssh, "npu-smi info"], text=True, timeout=15)):
        return
    script = prepare(state, jobs, worker["endpoint"])
    remote = 'set -eu; dir=$(mktemp -d); cd "$dir"; timeout 1500 python3 -'
    subprocess.run([*ssh, remote], input=script.encode(), check=True, timeout=1520)


if __name__ == "__main__":
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=Path.home() / ".local/state/tilelang-ledger")
    parser.add_argument("--prepare", metavar="HTTPS_LEDGER_URL")
    args = parser.parse_args()
    os.umask(0o077)
    with (args.state / "pilot.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = json.loads((args.state / "trusted.json").read_text(encoding="utf-8"))
        active = sync(args.state, cfg)
        if args.prepare:
            script = prepare(args.state, active, args.prepare)
            (args.state / "worker.py").write_text(script, encoding="utf-8")
    if not args.prepare and "idle_worker" in cfg:
        dispatch(args.state, active, cfg["idle_worker"])

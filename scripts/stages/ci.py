"""Team-only static review. Fetch blobs as bytes, never check out the PR."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from check import CASES, RULES, check, require
from feedback import DIVIDER, rejection
from report import STAGES, legacy_reference, operator_report, overview, pending_report, percent, stage

REPO = "Teeeio/advanced_compiler_agent"
BRANCH = "stage-reports"
CONTEXT = "operator/stage"
WEB = f"https://github.com/{REPO}"
RUN = f"{WEB}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd)


def api(endpoint, method="GET", **fields):
    args = ["gh", "api", "--method", method, f"repos/{REPO}/{endpoint}"]
    payload = None
    if fields:
        args.extend(["--input", "-"])
        payload = json.dumps(fields).encode()
    return json.loads(subprocess.check_output(args, input=payload))


def fetch(ref):
    git("fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "origin", ref)
    return git("rev-parse", "FETCH_HEAD").decode().strip()


def snapshots(rev, operators):
    # Inspect only the tracked submission files, without checking out the contributor's code.
    paths = [f"operators/{op}/submission/" for op in operators]
    blobs = {op: {} for op in operators}
    for line in git("ls-tree", "-rz", rev, "--", *paths).split(b"\0"):
        if not line:
            continue
        info, name = line.split(b"\t", 1)
        mode, kind, oid = info.decode().split()
        require(mode == "100644" and kind == "blob", "提交只允许普通文本文件")
        _, op, _, file = name.decode().split("/", 3)
        blobs[op][file] = oid
    return {op: {name: git("cat-file", "blob", oid) for name, oid in files.items()}
            for op, files in blobs.items()}


def scope(files):
    require(files, "没有发现提交文件")
    paths = [f["filename"].split("/") for f in files]
    op = paths[0][1] if len(paths[0]) > 1 else ""
    require(op in RULES and all(p[:3] == ["operators", op, "submission"] for p in paths),
            "仅允许单算子的 submission/ 目录，不可混入脚本、历史或其他算子")
    require(all(f["status"] in ("added", "modified", "removed") for f in files), "重命名需单独评审")
    return op


def confirmation(row, results, report_sha, experience="", *, hold=""):
    op = row["operator"]
    total, passed, tested = row["total"], row["passed"], row["tested"]
    score, metric, target = row["score"], row["metric"], row["target"]
    failed = sum(r["status"] == "failed" for r in results.values())
    decision = "已合入 team" if report_sha else "未自动合并"
    owner = " ".join(row["owner"].split())
    parts = [f"## {op} · {decision}",
             f"**材料审核通过** · `{stage(row)}` · `{row['route']}` · 负责人 {owner}"]
    if hold:
        parts.append(f"**合并提示**　{hold}")

    if score is not None:
        gap = score - target
        verdict = f"距目标还差 {-gap:.3f} 个百分点" if gap < 0 else "达到目标"
        parts.extend([f"### 平均 {metric} {verdict}",
                      f"| 平均 {metric} | 目标 | 正确性通过 | 性能实测 |\n"
                      "| --- | --- | --- | --- |\n"
                      f"| **{percent(score)}** | ≥ {target:g}% | {passed}/{total} | {tested}/{total} |"])
    elif not passed and not failed:
        parts.extend([f"### 本轮未实测，{total} 例待验证",
                      f"目标为全部用例通过正确性检查，平均 {metric} ≥ {target:g}%。"])
    else:
        pending = total - passed - failed
        detail = (f"运行失败 {failed} 例。" if failed else "") + (f"待验证 {pending} 例。" if pending else "")
        parts.extend([f"### 正确性通过 {passed}/{total} 例，性能实测 {tested}/{total} 例",
                      f"{detail}现有数据不足以计算全量平均 {metric}，目标为 {target:g}%。"])

    actions = []
    if row["status"] == "blocked":
        actions.append("> **阻塞原因**　" + " ".join(row["blocker"].split()))
    actions.append("> **下一步**　" + " ".join(row["next"].split()))
    parts.append("\n>\n".join(actions))
    if not results and (legacy := legacy_reference(experience)):
        parts.append("<details><summary>历史参考（不计入本轮成绩）</summary>\n\n"
                     f"{legacy}。\n\n</details>")
    if report_sha:
        root = f"{WEB}/blob/{report_sha}/reports"
        links = f"[逐例报告与经验]({root}/operators/{op}.md) · [进度表]({root}/README.md)"
    else:
        links = f"[提交规则]({WEB}/blob/team/docs/guides/stages.md)"
    return "\n\n".join(parts) + DIVIDER + "本次仅审核提交材料，未进行服务器复验或正式验收。\n\n" + links


def write_summary(message, sha):
    body = f"{message} · [检查日志]({RUN}) · [版本 {sha[:8]}]({WEB}/commit/{sha})"
    Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(body + "\n", encoding="utf8")
    return body


def review(event):
    num, original = event["number"], event["pull_request"]
    sha = original["head"]["sha"]
    pull = f"pulls/{num}"
    pr = api(pull)
    if pr["state"] != "open" or pr["head"]["sha"] != sha:
        print("过期事件，跳过")
        return
    require(pr["base"]["ref"] == "team", "目标分支已变化")
    internal = (pr["head"]["repo"]["full_name"] == REPO and
                pr["author_association"] in {"OWNER", "MEMBER", "COLLABORATOR"})

    def status(state, message):
        if internal:
            api(f"statuses/{sha}", "POST", state=state, context=CONTEXT,
                description=message[:120], target_url=RUN)

    status("pending", "正在核对阶段、提交范围和测量记录")
    op = None
    try:
        files = []
        for offset in range(0, pr["changed_files"], 100):
            files.extend(api(pull + f"/files?per_page=100&page={1 + offset // 100}"))
        require(len(files) == pr["changed_files"], "文件清单不完整")
        op = scope(files)
        require(fetch(f"refs/pull/{num}/head") == sha, "PR 已更新，请查看最新运行")
        data = snapshots(sha, [op])[op]
        row, results, lesson = check(op, data)
        previous = snapshots("HEAD", [op])[op]
        if previous and row["tested"]:
            old = json.loads(previous["submission.json"])
            current = json.loads(data["submission.json"])
            same = all(current[k] == old[k] for k in ("candidate_sha256", "route"))
            require(same or data["results.jsonl"] != previous.get("results.jsonl"),
                    "实现或路线已变化，请随附新测量，不能沿用旧成绩")
        # Render before merging too, to catch incompatible evidence.
        operator_report(row, CASES[op], results, lesson)
    except (ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as err:
        detail = str(err) if isinstance(err, ValueError) else "请核对必填字段、文件格式及检查日志"
        if isinstance(err, KeyError):
            detail = f"缺少必填字段 {err}"
        detail = " ".join(detail.splitlines())[:170]
        status("failure", detail)
        print(f"::error title=阶段审核未通过::{detail.replace('%', '%25')}")
        body = write_summary(rejection(op, detail, sha), sha)
        if internal:
            current = api(pull)
            if current["state"] == "open" and current["head"]["sha"] == sha:
                api(f"issues/{num}/comments", "POST", body=f"@{pr['user']['login']} {body}")
        raise
    status("success", f"材料审核通过 · {op} · {STAGES[row['stage']]}")
    current = api(pull)
    reasons = []
    if current["draft"]:
        reasons.append("当前为草稿，请在准备好后转为 Ready for review。")
    if not internal:
        reasons.append("该提交不在组内自动合并范围，请联系维护者审核。")
    elif not pr["head"]["ref"].startswith("submit/"):
        reasons.append("当前分支不以 `submit/` 开头，请联系维护者合并。")
    if reasons:
        write_summary(confirmation(row, results, None, lesson, hold="".join(reasons)), sha)
        return
    require(current["head"]["sha"] == sha and current["base"]["ref"] == "team"
            and current["base"]["sha"] == git("rev-parse", "HEAD").decode().strip(), "版本已变化，请重新检查")
    result = api(pull + "/merge", "PUT", sha=sha, merge_method="squash",
                 commit_title=f"ops({op}): {row['stage']} (#{num})")
    require(result["merged"], "合并未完成")
    print("Merged", op, result["sha"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("merge_sha=" + result["sha"], file=output)


def publish():
    # Keep generated files off team. A normal fast-forward push rejects competing updates.
    tip = fetch("refs/heads/team")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        url = f"https://github.com/{REPO}.git"
        git("init", "-q", "-b", BRANCH, cwd=root)
        git("remote", "add", "origin", url, cwd=root)
        reports = root / "reports"
        previous = {}
        if git("ls-remote", "--heads", url, f"refs/heads/{BRANCH}"):
            git("fetch", "-q", "--depth=1", "origin", BRANCH, cwd=root)
            git("merge", "--ff-only", "FETCH_HEAD", cwd=root)
            old = json.loads((reports / "progress.json").read_bytes())
            previous = {(r["operator"], r["route"]): r for r in old["operators"]}
        (reports / "operators").mkdir(parents=True, exist_ok=True)
        progress = []
        merged = os.environ.get("MERGE_SHA")
        reviewed = None
        for op, data in snapshots(tip, RULES).items():
            path = reports / "operators" / f"{op}.md"
            if not data:
                path.write_text(pending_report(op), encoding="utf8")
                continue
            tree_id = git("rev-parse", f"{tip}:operators/{op}/submission").decode().strip()
            row, results, lesson = check(op, data)
            old = previous.get((op, row["route"]), {})
            if old.get("tree") == tree_id:
                row.update(commit=old["commit"], updated=old["updated"])
            else:
                rev = api(f"commits?sha={tip}&path=operators/{op}/submission&per_page=1")[0]
                row.update(commit=rev["sha"], updated=rev["commit"]["committer"]["date"][:10])
            row["tree"] = tree_id
            if old.get("metric") != row["metric"] or old.get("total") != row["total"]:
                old = {}
            row.update(best=old.get("best"), best_commit=old.get("best_commit"))
            if row["score"] is not None and (row["best"] is None or row["score"] > row["best"]):
                row.update(best=row["score"], best_commit=row["commit"])
            progress.append(row)
            if row["commit"] == merged:
                reviewed = row, results, lesson
            text = operator_report(row, CASES[op], results, lesson)
            path.write_text(text, encoding="utf8")
        catalog = {op: dict(rule, total=len(CASES[op])) for op, rule in RULES.items()}
        (reports / "progress.json").write_text(json.dumps({"schema":1, "operators":progress, "catalog":catalog},
            ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        (reports / "README.md").write_text(overview(progress), encoding="utf8")
        git("add", "--", "reports", cwd=root)
        if git("diff", "--cached", "--name-only", cwd=root):
            git("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit", "-qm", f"reports: update from team {tip[:12]}", cwd=root)
            git("-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                "push", "origin", f"HEAD:refs/heads/{BRANCH}", cwd=root)
        print(f"已发布 {len(progress)} 项，来源 {tip}")
        if reviewed:
            pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())["pull_request"]
            version = git("rev-parse", "HEAD", cwd=root).decode().strip()
            row, results, lesson = reviewed
            # GitHub already sends a merge notification. Only failures need a PR comment.
            write_summary(confirmation(row, results, version, lesson), merged)
            # GitHub can leave branches behind after a GITHUB_TOKEN merge.
            branch = pr["head"]["ref"]
            ref = f"refs/heads/{branch}"
            head = pr["head"]["sha"]
            if (branch.startswith("submit/") and git("ls-remote", "--heads", url, ref).split()[:1] == [head.encode()]
                    and not api(f"pulls?state=open&base={branch}")):
                git("-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                    "push", f"--force-with-lease={ref}:{head}", "origin", ":" + ref, cwd=root)


if __name__ == "__main__":
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "非团队仓库")
    if sys.argv[1] == "review":
        review(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()))
    elif sys.argv[1] == "publish":
        publish()

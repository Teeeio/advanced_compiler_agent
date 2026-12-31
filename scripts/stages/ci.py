"""Static operator review from team. Read PR blobs as bytes, never execute them."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from check import (MFU_CORRECTIONS, RULES, active_case_set, active_case_source, check, check_merge, development_cases,
                   passing_score, require, require_current_case_set)
from feedback import DIVIDER, rejection
from problems import ProblemError, review_problems, snapshot
from report import STAGES, auto_note, operator_report, overview, pending_report, percent, stage
from visual import overview_svg

REPO = "Teeeio/advanced_compiler_agent"
BRANCH = "stage-reports"
CONTEXT = "operator/stage"
WEB = f"https://github.com/{REPO}"
RUN = f"{WEB}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
# Approved external author -> personal source repository. Numeric GitHub IDs
# remain stable across renames. No private mirror access or write grant implied.
SOURCES_BY_AUTHOR = {
    77257724: 1491076015,   # theBei
    154060275: 1512411593,  # wronganswerstu
    167294696: 1491027805,  # qingwanruojun
    307502511: 1472919811,  # xiaolv-667 (upstream in the same network)
}


def trusted(pr):
    source = pr["head"]["repo"]
    if not source:
        return False
    member = pr["author_association"] in {"OWNER", "MEMBER", "COLLABORATOR"}
    if source["full_name"] == REPO:
        return member
    author = pr["user"]["id"]
    return (source["owner"]["type"] == "User" and source["owner"]["id"] == author
            and (member or SOURCES_BY_AUTHOR.get(author) == source["id"]))


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd)


def api(endpoint, method="GET", **fields):
    path = endpoint if endpoint == "graphql" else f"repos/{REPO}/{endpoint}"
    args = ["gh", "api", "--method", method, path]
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
    require(op in RULES and all(len(p) > 3 and p[:3] == ["operators", op, "submission"] for p in paths),
            "仅允许单算子的 submission/ 目录，不可混入脚本、历史或其他算子")
    require(all(f["status"] in ("added", "modified", "removed") for f in files), "重命名需单独评审")
    return op


def check_update(row, data, previous):
    old = json.loads(previous["submission.json"]) if previous else {}
    check_merge(row, passing_score(row["operator"], previous), previous_case_set=old.get("case_set"))
    if previous and row["tested"]:
        current = json.loads(data["submission.json"])
        same = all(current.get(k) == old.get(k) for k in ("candidate_sha256", "route", "case_set"))
        require(same or data["results.jsonl"] != previous.get("results.jsonl"),
                "实现或路线已变化，请随附新测量，不能沿用旧成绩")


def confirmation(row, results, *, hold=""):
    op = row["operator"]
    total, passed, tested = row["total"], row["passed"], row["tested"]
    score, metric, target = row["score"], row["metric"], row["target"]
    failed = sum(r["status"] == "failed" for r in results.values())
    decision = "未自动合并" if hold else "已合入 team"
    owner = " ".join(row["owner"].split())
    parts = [f"## {op} · {decision}",
             f"**材料审核通过** · `{stage(row)}` · `{row['route']}` · 负责人 {owner}"]
    if hold:
        parts.append(f"> **未合并原因**　{hold}")

    if score is not None:
        gap = score - target
        verdict = f"距目标还差 {-gap:.3f} 个百分点" if gap < 0 else "达到目标"
        parts.extend([f"### 平均 {metric} {verdict}",
                      f"| 平均 {metric} | 目标 | 正确性通过 | 性能实测 |\n"
                      "| --- | --- | --- | --- |\n"
                      f"| **{percent(score)}** | ≥ {target:g}% | {passed}/{total} | {tested}/{total} |"])
    elif not passed and not failed:
        parts.append(f"### 本次未提交实测结果（共 {total} 例）")
    else:
        parts.append(f"### 正确性通过 {passed}/{total} 例，性能实测 {tested}/{total} 例")
        pending = total - passed - failed
        counts = [f"{label} {n} 例" for label, n in (("运行失败", failed), ("待验证", pending)) if n]
        if counts:
            parts.append("，".join(counts) + "。")
    return "\n\n".join(parts)


def write_summary(message, sha, *, report_url=None):
    links = [f"[本次逐例报告]({report_url})"] if report_url else []
    links.extend([f"[检查日志]({RUN})", f"[版本 {sha[:8]}]({WEB}/commit/{sha})"])
    body = message + DIVIDER + " · ".join(links)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf8") as summary:
        print(body, file=summary, end="\n\n")
    return body


def notified(num, sha, heading, marker=""):
    # Match our own notification, not a contributor quoting its text.
    comments = api(f"issues/{num}/comments?per_page=100")
    return any(c["user"]["login"] == "github-actions[bot]" and f"/commit/{sha}" in c["body"]
               and heading in c["body"] and ("<!-- pr-body:" not in c["body"] or marker in c["body"])
               for c in comments)


def review(event):
    num = event["number"]
    pull = f"pulls/{num}"
    pr = api(pull)
    manual = "pull_request" not in event
    sha = pr["head"]["sha"]
    if pr["state"] != "open" or (not manual and event["pull_request"]["head"]["sha"] != sha):
        print("过期事件，跳过")
        return
    if not trusted(pr):
        if pr["draft"] or pr["base"]["ref"] != "team":
            return
        heading = "来源待核验"
        body = write_summary(
            f"## #{num} · {heading}\n\n等待维护者核对提交人和来源仓库，材料尚未审核。"
            "核验后会补查本 PR，无需重新提交。", sha)
        # A commit status applies to every PR sharing this SHA, while source approval is PR-specific.
        if not notified(num, sha, heading):
            api(f"issues/{num}/comments", "POST", body=body)
        print(f"#{num} {heading}，材料尚未审核")
        if not manual:
            print(f"::error title={heading}::PR #{num} 材料尚未审核")
            raise ValueError(f"PR #{num} {heading}")
        return
    branch = pr["head"]["ref"]
    files = []
    for offset in range(0, pr["changed_files"], 100):
        files.extend(api(pull + f"/files?per_page=100&page={1 + offset // 100}"))
    paths = [f["filename"] for f in files]
    if not (branch.startswith(("submit/", "feat/op-")) or
            any(p.startswith(("operators/", "03-算子交付/")) or p.endswith("submission.json") for p in paths)):
        print(f"#{num} 公共改动，由维护者单独评审")
        return
    if pr["draft"] and not any(p.startswith("operators/") and "/submission/" in p for p in paths):
        return

    pr_body = pr.get("body") or ""

    def status(state, message):
        api(f"statuses/{sha}", "POST", state=state, context=CONTEXT,
            description=message[:120], target_url=RUN)

    wrong_base = pr["base"]["ref"] != "team"
    wrong_branch = not branch.startswith("submit/")
    if wrong_base or (wrong_branch and not pr["draft"]):
        issues = []
        if wrong_base:
            issues.append("- 目标分支有误。请在 PR 中将 base 改为 `Teeeio/advanced_compiler_agent:team`，核对文件差异。")
        if wrong_branch:
            issues.append("- 来源分支缺少 `submit/` 前缀。请从最新的 `team` 整理到 `submit/<算子名>-<简述>`。")
        try:
            scope(files)
        except ValueError:
            issues.append("- 提交范围不符。只保留一个 `operators/<算子名>/submission/` 目录，旧版成绩写入经验并标注来源。")
        heading = "提交方式需调整"
        if not notified(num, sha, heading):
            body = write_summary(DIVIDER.join((
                f"**{heading} · 未合并**", "**原因与修改建议**\n\n" + "\n".join(issues),
                f"维护者已安排代迁移的旧版 PR 无需重复提交。\n\n[提交示例]({WEB}/blob/team/docs/guides/examples.md)"
                f" · [提交指南]({WEB}/blob/team/CONTRIBUTING.md)"
            )), sha)
            current = api(pull)
            if (current["state"] == "open" and current["head"]["sha"] == sha and trusted(current)
                    and current["base"]["ref"] == pr["base"]["ref"] and not current["draft"]):
                api(f"issues/{num}/comments", "POST", body=f"@{pr['user']['login']} {body}")
        return
    # A body-only fix keeps the head SHA. A missed edited event must still be recoverable.
    marker = "<!-- pr-body:" + hashlib.sha256(pr_body.encode()).hexdigest() + " -->"
    if event.get("sweep") and notified(num, sha, "审核未通过", marker):
        print(f"#{num} 此版本已反馈，等待修正")
        return
    status("pending", "正在核对阶段、提交范围和测量记录")
    op = None
    try:
        require(len(files) == pr["changed_files"], "文件清单不完整")
        op = scope(files)
        require(fetch(f"refs/pull/{num}/head") == sha, "PR 已更新，请查看最新运行")
        data = snapshots(sha, [op])[op]
        row, results, lesson = check(op, data)
        require_current_case_set(op, row)
        # A batch may already have merged earlier PRs since checkout.
        base = fetch("refs/heads/team")
        previous = snapshots(base, [op])[op]
        if previous:
            ancestor = api(f"compare/{base}...{sha}?per_page=1")["merge_base_commit"]["sha"]
            if ancestor != base:
                fetch(ancestor)
                require(not git("diff", "--no-renames", "--name-only", ancestor, base, "--",
                                f"operators/{op}/submission/"), "同一算子的提交基线已更新，请先同步 team")
        check_update(row, data, previous)
        # Render before merging too, to catch incompatible evidence.
        cases = development_cases(op, row.get("case_set"))
        operator_report(row, cases, results, lesson)
        overview_svg(row, results)
        problems = review_problems(pr_body, row, results, cases)
    except (ValueError, KeyError, TypeError, AttributeError) as err:
        detail = str(err) if isinstance(err, ValueError) else "请核对必填字段、文件格式及检查日志"
        if isinstance(err, KeyError):
            detail = f"缺少必填字段 {err}"
        detail = " ".join(detail.splitlines())[:170]
        status("failure", detail)
        print(f"::error title=阶段审核未通过::{detail.replace('%', '%25')}")
        body = write_summary(rejection(op, err if isinstance(err, ProblemError) else detail, sha), sha)
        current = api(pull)
        if (current["state"] == "open" and current["head"]["sha"] == sha and trusted(current)
                and (current.get("body") or "") == pr_body):
            if isinstance(err, ProblemError):
                body += "\n\n" + marker
            if not notified(num, sha, "审核未通过", marker):
                api(f"issues/{num}/comments", "POST", body=f"@{pr['user']['login']} {body}")
        raise
    status("success", f"材料审核通过 · {op} · {STAGES[row['stage']]}")
    current = api(pull)
    reasons = []
    if current["draft"]:
        reasons.append("当前 PR 为草稿")
    if not trusted(current):
        reasons.append("该提交不在组内自动合并范围")
    elif not current["head"]["ref"].startswith("submit/"):
        reasons.append("分支名未以 `submit/` 开头")
    if reasons:
        write_summary(confirmation(row, results, hold="，".join(reasons)), sha)
        return
    require(current["state"] == "open" and current["head"]["sha"] == sha and current["base"]["ref"] == "team"
            and (current.get("body") or "") == pr_body
            and git("ls-remote", "origin", "refs/heads/team").split()[:1] == [base.encode()],
            "版本已变化，请重新检查")
    # GraphQL succeeds for the audited fork heads that the REST merge rejected with 403.
    merge = {
        "query": """mutation($input: MergePullRequestInput!) {
          mergePullRequest(input: $input) {
            pullRequest { merged mergeCommit { oid } }
          }
        }""",
        "variables": {"input": {
            "pullRequestId": pr["node_id"],
            "expectedHeadOid": sha,
            "mergeMethod": "SQUASH",
            "commitHeadline": f"ops({op}): {row['stage']} (#{num})",
            "commitBody": snapshot(row["route"], problems, case_set=row.get("case_set")),
        }},
    }
    response = api("graphql", "POST", **merge)
    result = response["data"]["mergePullRequest"]["pullRequest"]
    require(result["merged"], "合并未完成")
    merged_sha = result["mergeCommit"]["oid"]
    print("Merged", op, merged_sha)
    if manual:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("batch_merged=yes", file=output)
        write_summary(confirmation(row, results), merged_sha,
                      report_url=f"{WEB}/blob/{BRANCH}/reports/operators/{op}.md")
        return
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("merge_sha=" + merged_sha, file=output)


def review_queue(event):
    if "pull_request" in event:
        return review(event)
    kind = os.environ["GITHUB_EVENT_NAME"]
    require(kind in ("workflow_dispatch", "schedule") and
            os.environ["GITHUB_REF"] == "refs/heads/team", "只允许在 team 上复查")
    sweep = kind == "schedule" or event["inputs"]["pr_numbers"] == "scan"
    if sweep:
        numbers = []
        page = 1
        while True:
            pulls = api(f"pulls?state=open&per_page=100&page={page}")
            numbers.extend(p["number"] for p in pulls if not p["draft"])
            if len(pulls) < 100:
                break
            page += 1
        print(f"定时补查 · 发现 {len(numbers)} 个非草稿 PR")
    else:
        numbers = [part.strip() for part in event["inputs"]["pr_numbers"].split(",")]
        require(all(n.isascii() and n.isdecimal() and int(n) > 0 for n in numbers), "请输入逗号分隔的 PR 编号")
    failed = []
    for num in dict.fromkeys(map(int, numbers)):
        print(f"::group::PR #{num}", flush=True)
        try:
            review({"number": num, "sweep": sweep})
        except (ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as err:
            print(f"PR #{num} 未完成 · {type(err).__name__}", flush=True)
            failed.append(num)
        finally:
            print("::endgroup::", flush=True)
    require(not failed, f"请核对以下 PR 的检查记录 {failed}")


def save_chart(reports, row, results):
    path = reports / "versions" / row["operator"] / (row["commit"] + ".svg")
    if row.get("mfu_correction") or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(overview_svg(row, results), encoding="utf8")


def changed_versions(tip, op, last_commit):
    # Several PRs for one operator can merge before a single report job runs.
    page = 1
    while True:
        commits = api(f"commits?sha={tip}&path=operators/{op}/submission&per_page=100&page={page}")
        for rev in commits:
            if rev["sha"] == last_commit:
                return
            yield rev["sha"], rev["commit"]["committer"]["date"][:10]
        if len(commits) < 100:
            return
        page += 1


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
            previous = {r["operator"]: r for r in old["operators"]}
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
            old = previous.get(op, {})
            if old.get("tree") == tree_id:
                row.update(commit=old["commit"], updated=old["updated"])
            else:
                versions = changed_versions(tip, op, old.get("commit"))
                row["commit"], row["updated"] = next(versions)
                for sha, date in versions:
                    prior, records, _ = check(op, snapshots(fetch(sha), [op])[op])
                    prior.update(commit=sha, updated=date)
                    save_chart(reports, prior, records)
            row["tree"] = tree_id
            row["auto_note"] = auto_note(row)
            save_chart(reports, row, results)
            if any(old.get(k) != row.get(k) for k in ("route", "metric", "total", "case_set", "mfu_peak")):
                old = {}
            row.update(best=old.get("best"), best_commit=old.get("best_commit"))
            if row["score"] is not None and (row["best"] is None or row["score"] > row["best"]):
                row.update(best=row["score"], best_commit=row["commit"])
            progress.append(row)
            if row["commit"] == merged:
                reviewed = row, results
            text = operator_report(row, development_cases(op, row.get("case_set")), results, lesson)
            path.write_text(text, encoding="utf8")
        catalog = {}
        for op, rule in RULES.items():
            profile_id = active_case_set(op)
            catalog[op] = dict(rule, total=len(development_cases(op, profile_id)), case_source=active_case_source(op))
            if profile_id:
                catalog[op].update(case_set=profile_id, historic_total=len(development_cases(op)))
        (reports / "progress.json").write_text(json.dumps({
            "schema": 1, "operators": progress, "catalog": catalog, "metric_corrections": MFU_CORRECTIONS,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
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
            row, results = reviewed
            # GitHub already sends a merge notification. Only failures need a PR comment.
            report_url = f"{WEB}/blob/{version}/reports/operators/{row['operator']}.md"
            write_summary(confirmation(row, results), merged, report_url=report_url)
            # GitHub can leave branches behind after a GITHUB_TOKEN merge.
            branch = pr["head"]["ref"]
            ref = f"refs/heads/{branch}"
            head = pr["head"]["sha"]
            if (pr["head"]["repo"]["full_name"] == REPO and branch.startswith("submit/")
                    and git("ls-remote", "--heads", url, ref).split()[:1] == [head.encode()]
                    and not api(f"pulls?state=open&base={branch}")):
                git("-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                    "push", f"--force-with-lease={ref}:{head}", "origin", ":" + ref, cwd=root)


if __name__ == "__main__":
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "非团队仓库")
    if sys.argv[1] == "review":
        review_queue(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()))
    elif sys.argv[1] == "publish":
        publish()

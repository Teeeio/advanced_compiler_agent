"""Team-only static review. Fetch blobs as bytes, never check out the PR."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from check import CASES, RULES, check, require
from report import operator_report, overview

REPO = "Teeeio/advanced_compiler_agent"
BRANCH = "stage-reports"
CONTEXT = "operator/stage"
RUN = f"https://github.com/{REPO}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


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


def snapshot(rev, op):
    prefix = f"operators/{op}/submission/"
    files = {}
    for line in git("ls-tree", "-rz", rev, "--", prefix).split(b"\0"):
        if not line:
            continue
        info, name = line.split(b"\t", 1)
        mode, kind, oid = info.decode().split()
        require(mode == "100644" and kind == "blob", "提交只允许普通数据文件")
        files[name.decode()[len(prefix):]] = oid
    require(len(files) <= 6, "试点只接收规定的六种文件")
    return {name:git("cat-file", "blob", oid) for name, oid in files.items()}


def scope(files):
    require(0 < len(files) <= 6, "每个 PR 只提交一个算子的材料")
    paths = [f["filename"].split("/") for f in files]
    op = paths[0][1] if len(paths[0]) > 1 else ""
    require(op in RULES and all(p[:3] == ["operators", op, "submission"] for p in paths),
            "仅允许单算子的 submission/ 目录，不可混入脚本、历史或其他算子")
    require(all(f["status"] in ("added", "modified", "removed") for f in files), "重命名需单独评审")
    return op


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
    try:
        files = api(pull + "/files?per_page=100")
        require(len(files) == pr["changed_files"], "文件清单不完整")
        op = scope(files)
        require(fetch(f"refs/pull/{num}/head") == sha, "PR 已更新，请查看最新运行")
        data = snapshot(sha, op)
        row, results, lesson = check(op, data)
        previous = snapshot("HEAD", op)
        if previous and row["tested"]:
            code = "candidate/" + RULES[op][0]
            require(data[code] == previous.get(code) or data["results.jsonl"] != previous.get("results.jsonl"),
                    "实现已变化，请随附新测量，不能沿用旧成绩")
        # Render before merging too, to catch incompatible evidence.
        operator_report(dict(row, commit=sha, updated=pr["updated_at"][:10], best=None), CASES[op], results, lesson)
    except (ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as err:
        detail = str(err) if isinstance(err, ValueError) else "请核对必填字段、文件格式及检查日志"
        detail = detail.replace("\n", " ")[:170]
        status("failure", detail)
        if internal and api(pull)["head"]["sha"] == sha:
            api(f"issues/{num}/comments", "POST", body=(
                f"@{pr['user']['login']} 本次分阶段审核未通过，已阻止自动合并。\n\n"
                f"> {detail}\n\n请在原分支修正并推送。[检查日志]({RUN}) · 版本 {sha[:10]}"))
        raise
    status("success", f"{op} · {row['stage']} · {row['tested']}/{row['total']} 例已测")
    current = api(pull)
    if not internal or current["draft"] or not pr["head"]["ref"].startswith("submit/"):
        print("只提供检查结果，草稿、外部或非 submit 分支由维护者处理")
        return
    require(current["head"]["sha"] == sha and current["base"]["ref"] == "team"
            and current["base"]["sha"] == git("rev-parse", "HEAD").decode().strip(), "版本已变化，请重新检查")
    result = api(pull + "/merge", "PUT", sha=sha, merge_method="squash",
                 commit_title=f"ops({op}): {row['stage']} (#{num})")
    require(result["merged"], "合并未完成")
    print("Merged", op, result["sha"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("merged=true", file=output)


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
        for op in RULES:
            data = snapshot(tip, op)
            if not data:
                continue
            row, results, lesson = check(op, data)
            rev = api(f"commits?sha={tip}&path=operators/{op}/submission&per_page=1")[0]
            row.update(commit=rev["sha"], updated=rev["commit"]["committer"]["date"][:10])
            old = previous.get((op, row["route"]), {})
            row.update(best=old.get("best"), best_commit=old.get("best_commit"))
            if row["score"] is not None and (row["best"] is None or row["score"] > row["best"]):
                row.update(best=row["score"], best_commit=row["commit"])
            progress.append(row)
            text = operator_report(row, CASES[op], results, lesson)
            (reports / "operators" / f"{op}.md").write_text(text, encoding="utf8")
        require(progress, "暂无试点提交")
        (reports / "progress.json").write_text(json.dumps({"schema":1, "operators":progress},
            ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        (reports / "README.md").write_text(overview(progress), encoding="utf8")
        git("add", "--", "reports", cwd=root)
        if git("diff", "--cached", "--name-only", cwd=root):
            git("-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit", "-qm", f"reports: update from team {tip[:12]}", cwd=root)
            git("-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                "push", "origin", f"HEAD:refs/heads/{BRANCH}", cwd=root)
        print(f"已发布 {len(progress)} 项，来源 {tip}")


if __name__ == "__main__":
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "非试点仓库")
    if sys.argv[1] == "review":
        review(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()))
    elif sys.argv[1] == "publish":
        publish()

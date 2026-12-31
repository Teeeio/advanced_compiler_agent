"""Prepare, check and publish one operator PR using the current team rules."""
import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from zipfile import ZipFile

REPO = "Teeeio/advanced_compiler_agent"
TEAM_URL = f"https://github.com/{REPO}.git"
TEAM_REF = "refs/heads/team"
STAGES = {"migration": "S1", "correctness": "S2", "optimization": "S3", "candidate": "S4"}
PROBLEM_DRAFT = "- 主题 | 状态 | 官方 case_id 或算子级 | 现象及证据 | 已试及结果 | 所需支持或下一步"


def git(*args):
    return subprocess.check_output(["git", *args])


def github(path, *, method="GET", payload=None):
    args = ["gh", "api", "--method", method, path]
    if payload is not None:
        args += ["--input", "-"]
    data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    return json.loads(subprocess.check_output(args, input=data))


def prepare_body(folder, output, pr):
    body = output / "pr.md"
    if not body.exists():
        if pr is None:
            meta = json.loads((folder / "submission.json").read_text(encoding="utf-8-sig"))
            summary = " ".join(meta["summary"].split())
            next_step = " ".join(meta["next"].split())
            draft = (f"## 本轮提交\n\n{summary}\n\n"
                     f"## 下一步\n\n{next_step}\n\n## 问题反馈\n\n{PROBLEM_DRAFT}\n")
        else:
            draft = pr.get("body") or ""
        output.mkdir(parents=True, exist_ok=True)
        body.write_text(draft, encoding="utf-8", newline="\n")
        print(f"已生成 {body}，请核对正文与当前材料。", flush=True)
    data = body.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"请将 {body} 保存为无 BOM 的 UTF-8。")
    data.decode("utf-8")
    return data


def check_body(op, base, body):
    # Run the validator and its data from team, even when this branch is stale.
    with TemporaryDirectory() as directory:
        trusted = Path(directory)
        with ZipFile(io.BytesIO(git("archive", "--format=zip", base, "scripts/stages"))) as archive:
            archive.extractall(trusted)
        markdown = trusted / "pr.md"
        markdown.write_bytes(body)
        result = subprocess.check_output([
            sys.executable, "-E", "-B", "-X", "utf8", str(trusted / "scripts/stages/check.py"), op,
            "--base", base, "--pr-body", str(markdown),
        ])
    return json.loads(result)


def review_branch(folder, base):
    try:
        ancestor = git("merge-base", base, "HEAD").decode().strip()
    except subprocess.CalledProcessError as err:
        if err.returncode == 1:
            raise ValueError("找不到与 team 的共同基线。浅克隆请先拉全历史。") from None
        raise
    if git("diff", "--no-renames", "--name-only", ancestor, base, "--", folder.as_posix()):
        raise ValueError("同一算子的提交基线已更新，请先同步 team 并核对本轮材料。")
    return ancestor


def publish(args, row, folder, base, ancestor, body, pr):
    head = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain", "--untracked-files=all", "--", folder.as_posix()):
        raise ValueError("请先提交算子目录的本地改动，再推送原分支并重跑。")
    files = git("diff", "--no-renames", "--name-only", "-z", ancestor, head).split(b"\0")[:-1]
    prefix = (folder.as_posix() + "/").encode()
    if not files or not all(path.startswith(prefix) for path in files):
        raise ValueError("PR 必须只改动本算子的 submission/ 目录。")
    if git("diff", "--find-renames", "--diff-filter=R", "--name-only", ancestor, head):
        raise ValueError("算子 PR 包含重命名，需单独评审。")
    committed = {}
    for entry in git("ls-tree", "-rz", head, "--", folder.as_posix()).split(b"\0")[:-1]:
        info, name = entry.split(b"\t", 1)
        mode, kind, oid = info.decode().split()
        if mode != "100644" or kind != "blob":
            raise ValueError("提交只允许普通文本文件，请检查 Git 文件模式。")
        committed[name.decode()] = git("cat-file", "blob", oid)
    working = {p.as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    if working != committed:
        raise ValueError("工作区材料与 HEAD 的原始字节不同，请检查 LF 换行和本地生成文件。")

    if args.pr:
        path = f"repos/{REPO}/pulls/{args.pr}"
        current = github(path)
        if (current["state"] != "open" or current["base"]["ref"] != "team"
                or current["head"]["sha"] != head or not current["head"]["ref"].startswith("submit/")):
            raise ValueError("原 PR 必须仍开着、指向 team，且本地 HEAD 与已推送的 submit/ 分支一致。")
        if (current.get("body") or "") != (pr.get("body") or ""):
            raise ValueError("原 PR 正文刚被修改，请核对线上版本后重试。")
        payload = {"body": body}
    else:
        if args.head:
            owner, branch = args.head.split(":", 1)
        else:
            owner = REPO.split("/")[0]
            branch = git("branch", "--show-current").decode().strip()
        if not branch.startswith("submit/"):
            raise ValueError("来源分支须以 submit/ 开头。")
        source = f"{owner}/{REPO.split('/')[1]}"
        remote = git("ls-remote", "https://github.com/" + source + ".git", f"refs/heads/{branch}").split()
        if not remote or remote[0].decode() != head:
            raise ValueError("远端分支与当前 HEAD 不一致，请先提交并推送。")
        path = f"repos/{REPO}/pulls"
        qualified = f"{owner}:{branch}"
        for existing in github(path + "?" + urlencode({"head": qualified, "base": "team", "state": "open"})):
            raise ValueError(f"已有原 PR #{existing['number']}，请使用 --pr {existing['number']}。")
        title = f"[{STAGES[row['stage']]}] {row['operator']} · {row['route']}"
        payload = dict(title=title, body=body, base="team", head=qualified, draft=args.draft,
                       maintainer_can_modify=True)

    if git("ls-remote", TEAM_URL, TEAM_REF).split()[:1] != [base.encode()]:
        raise ValueError("team 在检查后更新了，重新运行提交入口。")
    if args.pr and body == (pr.get("body") or ""):
        print(f"原 PR 正文已一致 {pr['html_url']}")
        return
    result = github(path, method="PATCH" if args.pr else "POST", payload=payload)
    print(f"已发布 {result['html_url']}")


def main():
    parser = argparse.ArgumentParser(description="生成或读取 pr.md，按最新 team 自检，获授权后发布同一份正文。")
    parser.add_argument("operator", metavar="OP")
    parser.add_argument("--pr", type=int, metavar="NUMBER", help="使用原 PR，首次起稿时读取其正文")
    parser.add_argument("--publish", action="store_true", help="自检通过后创建 PR 或仅更新原 PR 正文")
    parser.add_argument("--head", metavar="OWNER:BRANCH", help="从个人 Fork 创建 PR 时指定已推送的分支")
    parser.add_argument("--draft", action="store_true", help="创建草稿 PR")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.operator):
        parser.error("请指定算子名，例如 AddFwdOp。")
    if args.pr is not None and args.pr <= 0:
        parser.error("--pr 须为正整数。")
    if (args.head or args.draft) and (not args.publish or args.pr):
        parser.error("--head 和 --draft 仅用于 --publish 创建新 PR。")
    if args.head and not re.fullmatch(r"[A-Za-z0-9-]+:submit/[A-Za-z0-9_./-]+", args.head):
        parser.error("--head 格式为 OWNER:submit/分支名。")
    folder = Path("operators") / args.operator / "submission"
    output = Path("reports/local") / args.operator
    try:
        pr = github(f"repos/{REPO}/pulls/{args.pr}") if args.pr else None
        body = prepare_body(folder, output, pr)
        git("fetch", "--quiet", "--no-tags", "--filter=blob:none", TEAM_URL, TEAM_REF)
        base = git("rev-parse", "FETCH_HEAD").decode().strip()
        print(f"审核规则 team@{base}", flush=True)
        row = check_body(args.operator, base, body)
        ancestor = review_branch(folder, base)
        print(f"自检通过 {output / 'pr.md'}", flush=True)
        if args.publish:
            publish(args, row, folder, base, ancestor, body.decode("utf-8"), pr)
    except subprocess.CalledProcessError as err:
        parser.exit(err.returncode, "提交入口已停止，请根据上方错误修正后重试。\n")
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.exit(1, f"提交入口已停止。{err}\n")


if __name__ == "__main__":
    main()

"""Read team PR merge snapshots. Default to stdout; publication is for the trusted workflow."""
import base64
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

from check import CASES, HERE, ROUTES, development_cases, require
from ci import BRANCH, REPO, WEB, api, git
from problems import STAMP, TOPICS, parse_problems

LEGACY = json.loads((HERE / "legacy_problems.json").read_bytes())
QUERY = """
query($endCursor: String) {
  repository(owner:"Teeeio", name:"advanced_compiler_agent") {
    pullRequests(first:100, after:$endCursor, baseRefName:"team", states:[OPEN, MERGED],
                 orderBy:{field:CREATED_AT, direction:DESC}) {
      nodes { number isDraft mergedAt headRefName mergeCommit { oid messageHeadline messageBody } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""


def scan(pulls):
    # A late merge can supersede a newer PR number. Never mine editable PR text as accepted evidence.
    current, pending = {}, []
    for pr in sorted(pulls, key=lambda p: (p["mergedAt"] or "", p["number"]), reverse=True):
        num = pr["number"]
        if not pr["mergedAt"]:
            if not pr["isDraft"] and pr["headRefName"].startswith("submit/"):
                pending.append(num)
            continue
        merge = pr["mergeCommit"]
        match = re.fullmatch(r"ops\((\w+)\): \w+ \(#(\d+)\)", merge["messageHeadline"])
        if not match or match[1] not in CASES or int(match[2]) != num:
            continue
        op = match[1]
        old = LEGACY.get(str(num))
        if old:
            require(old["operator"] == op and merge["oid"].startswith(old["commit"]), "历史线索来源不符")
            route, entries = old["route"], old["items"]
        elif merge["messageBody"].startswith(STAMP):
            header, body = merge["messageBody"].split("\n\n", 1)
            route, _, case_set = header.removeprefix(STAMP).partition(" · ")
            entries = parse_problems(body.split("\n\n", 1)[0], development_cases(op, case_set or None))
        else:
            continue
        require(route in ROUTES, "合并记录中的路线无效")
        current.setdefault((route, op), (num, entries, bool(old)))
    return current, pending


def report(current, pending, patches):
    def link(n):
        return f"[#{n}]({WEB}/pull/{n})"

    # Identical issue titles or repeated iterations of one operator cannot vote twice.
    groups = defaultdict(list)
    active, history = [], []
    leads = defaultdict(list)
    for (route, op), (n, entries, old) in sorted(current.items()):
        for topic, state, case, evidence, attempt, request in entries:
            if not old and state == "已复现" and topic != "其他":
                groups[route, topic].append((op, n))
            if old and state == "已复现":
                leads[route, topic].append(n)
            # Inline code keeps text from PRs inert in Markdown.
            detail = (f"**{topic} · {state}**　{op} · {route} · {link(n)} · `{case}`\n\n"
                      f"- 现象　`{evidence}`\n- 已试　`{attempt}`\n- 下一步　`{request}`")
            (history if old else active).append((topic, route, op, detail))
    common = [(route, topic, hits) for (route, topic), hits in groups.items() if len(hits) >= 2]
    out = ["# 算子问题与共用优化建议", "",
           f"当前反馈 **{len(active)}** 条 · 共性评估 **{len(common)}** 组 · 在审 **{len(pending)}** 项 · 历史线索 **{len(history)}** 条", "",
           f"[进度](README.md) · [提交示例]({WEB}/blob/team/docs/guides/examples.md#问题反馈) · "
           f"[评估规则]({WEB}/blob/team/docs/guides/review.md) · [扫描记录]({WEB}/actions/workflows/operator-problems.yml)", "",
           "## 建议联合评估", "",
           "同一路线至少两个不同算子报告同一主题已复现。先确认根因，未知原因、待验证与旧记录不计。", ""]
    if not common:
        out += ["当前没有达到条件的组合。", ""]
    for route, topic, hits in sorted(common, key=lambda x: (-len(x[2]), x[0], x[1])):
        out += [f"### {route} · {topic} · {len(hits)} 个算子", "",
                "、".join(f"{op} {link(n)}" for op, n in hits), "", TOPICS[topic], ""]
    out += ["公共改动单独评审。保留原路径做同卡开关对照，核对所有受影响算子的正确性、逐例耗时与全量均值，出现回退先停用。", "",
            "## 共享编译器补丁线索", ""]
    shared = [sorted(ops) for ops in patches.values() if len(ops) >= 2]
    if not shared:
        out += ["未发现多项相同的编译器说明。", ""]
    for ops in sorted(shared):
        out += [f"**{len(ops)} 个算子附相同的编译器说明**　" +
                "、".join(f"[{op}]({WEB}/blob/team/operators/{op}/submission/candidate/OPENTILE_COMPILER.md)" for op in ops),
                "", "说明文件相同不代表每个算子都依赖该补丁。先复核生成指令并隔离补丁收益，再评估是否统一纳入工具链。", ""]
    if any(len(numbers) >= 2 for numbers in leads.values()):
        out += ["## 历史 PR 中相似的现象", ""]
    for (route, topic), numbers in sorted(leads.items()):
        if len(numbers) >= 2:
            out += [f"- {route} · {topic}　" + "、".join(map(link, numbers)) +
                    f"。{TOPICS[topic]}。仅为线索，须核对是否同因。"]
    out += ["", "## 等待审核", "", "、".join(map(link, pending)) or "暂无开放的非草稿 submit/ PR。", ""]
    for heading, records, note in (
            ("当前反馈", active, "同一算子同一路线只取最后合入的列表。已复现指提交者记录的现象，未做独立复验。"),
            ("历史线索", history, "人工按公开 PR 和随附材料整理，仅供复核。相同算子和路线有新反馈时自动替换。")):
        out += ["## " + heading, "", note, ""]
        if not records:
            out += ["暂无。", ""]
        for _, _, _, detail in sorted(records):
            out += [detail, ""]
    return "\n".join(out)


def publish(text):
    # A single-file update keeps the ledger and operator reports untouched.
    path = "reports/problems.md"
    old = next((e["sha"] for e in api(f"contents/reports?ref={BRANCH}") if e["path"] == path), None)
    data = text.encode()
    oid = subprocess.check_output(["git", "hash-object", "--stdin"], input=data).decode().strip()
    if old == oid:
        print("问题汇总无变化，跳过提交")
        return
    result = api("contents/" + path, "PUT", branch=BRANCH, message="reports: 更新算子问题与共用优化建议",
                 content=base64.b64encode(data).decode(), **({"sha": old} if old else {}))
    require(result["content"]["sha"] == oid, "汇总发布版本不符")
    print(result["content"]["html_url"])


if __name__ == "__main__":
    pages = json.loads(subprocess.check_output(["gh", "api", "graphql", "--paginate", "--slurp", "-f", "query="+QUERY]))
    pulls = [p for page in pages for p in page["data"]["repository"]["pullRequests"]["nodes"]]
    current, pending = scan(pulls)
    patches = defaultdict(list)
    for line in git("ls-tree", "-r", "HEAD", "--", "operators").decode().splitlines():
        if line.endswith("/submission/candidate/OPENTILE_COMPILER.md"):
            meta, path = line.split("\t")
            op = path.split("/")[1]
            if op in CASES:
                patches[meta.split()[2]].append(op)
    text = report(current, pending, patches)
    if sys.argv[1:] == ["--publish"]:
        require(os.environ.get("GITHUB_REPOSITORY") == REPO and os.environ.get("GITHUB_REF") == "refs/heads/team"
                and os.environ.get("GITHUB_EVENT_NAME") in ("schedule", "workflow_dispatch"), "仅团队定时或手动扫描可发布")
        print(f"扫描 {len(pulls)} 个 PR，{len(current)} 份有效快照，待审 {len(pending)}")
        publish(text)
    else:
        print(text, end="")

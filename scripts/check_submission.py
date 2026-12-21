"""只读检查实验包。--base 另检查已提交的单算子 PR 差异。"""
import argparse
import subprocess
from pathlib import Path

import yaml

from generate_report import ROOT, render, require


def check(folder, base=None):
    folder = folder.resolve()
    expected = render(folder)
    require((folder / "report.md").read_text("utf-8") == expected,
            "报告过期，请重新运行 scripts/generate_report.py")
    if base:
        diff = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", f"{base}...HEAD", "--"],
            cwd=ROOT, encoding="utf-8",
        )
        changed = set(diff.split("\0")) - {""}
        prefix = folder.relative_to(ROOT).as_posix() + "/"
        required = {prefix + name for name in ("experiment.yaml", "environment.json", "results.jsonl",
                                                "experience.yaml", "report.md")}
        require(required <= changed, f"PR 仍缺文件 {sorted(required - changed)}")
        pending = subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", prefix], cwd=ROOT)
        require(not pending, "实验目录内还有未提交的修改，请先核对 HEAD")
        op = folder.parent.parent.relative_to(ROOT).as_posix() + "/"
        for path in sorted(changed):
            if path.startswith("operators/"):
                require(path.startswith(op), f"混入其他交付包 {path}")
                require(not path.startswith(op + "experiments/") or path.startswith(prefix),
                        f"混入其他实验 {path}")
            require(not path.startswith("reports/"), f"单算子提交不应修改公共报告或历史归档 {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--base", help="比对已提交的分支，如 origin/team")
    args = parser.parse_args()
    try:
        check(args.folder, args.base)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, yaml.YAMLError) as error:
        parser.error(str(error))
    print("实验结构、用例集合与报告一致。未判定真机验收或经验准入。")

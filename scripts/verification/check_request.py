"""Check a committed pilot branch without executing PR code. Use a trusted tools checkout."""
import argparse
import hashlib
import subprocess

from pilot import CASES, validate


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=CASES)
    parser.add_argument("--base", default="origin/team")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    changes = git("diff", "--name-status", f"{args.base}...{args.head}").splitlines()
    if len(changes) != 3 or any(not row.startswith("A\t") for row in changes):
        parser.error("仅允许新增同一实验目录中的 3 份文件")
    docs = {line[2:]: git("show", f"{args.head}:{line[2:]}") for line in changes}
    try:
        source = validate(args.op, docs)
    except ValueError as exc:
        parser.error(str(exc))
    print(args.op, CASES[args.op], hashlib.sha256(source.encode()).hexdigest(), "请求格式与可信目录一致，未执行算子")

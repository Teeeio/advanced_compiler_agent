#!/usr/bin/env bash
# 用法  bash scripts/validation/run_correctness.sh [算子名]
# 旧入口可能回写算子目录。请在隔离副本核对设备与参数，见 docs/reproduce.md。
exec python -B "$(dirname "$0")/run.py" correctness "$@"

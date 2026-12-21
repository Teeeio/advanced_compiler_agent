#!/usr/bin/env bash
# 用法  bash scripts/validation/check_env.sh
# 请先按 docs/reproduce.md 核对物理设备映射。本脚本不申请卡位。
set -euo pipefail
device=${ASCEND_RT_VISIBLE_DEVICES:-}
if [[ ! "$device" =~ ^[0-9]+$ ]]; then
  echo "[未检查] 请用 ASCEND_RT_VISIBLE_DEVICES 指定已分配的单卡。" >&2
  exit 1
fi

board=$(npu-smi info -t board -i "$device")
name=$(awk -F: '/NPU Name/{gsub(/[[:space:]]/,"",$2); print $2}' <<<"$board")
if [[ "$name" != *9579* ]]; then
  echo "[FAIL] 设备 $device 型号 ${name:-未知}，预期 Ascend950PR 9579。" >&2
  exit 1
fi
if [[ ! -d "${ASCEND_HOME_PATH:-/usr/local/Ascend}" ]]; then
  echo "[FAIL] 未找到 CANN 目录，请核对 ASCEND_HOME_PATH。" >&2
  exit 1
fi
python -B -c 'import torch, torch_npu, tilelang, yaml'
echo "[环境] 设备 $device 型号 $name，CANN 目录存在，Python 包可导入。未执行算子测试。"

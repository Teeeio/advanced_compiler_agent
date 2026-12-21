#!/usr/bin/env bash
# 在已分配设备的 950PR 主机上，从仓库根目录恢复环境。
#
#   bash scripts/setup/restore.sh              # 装依赖、编译示例、写入工具链锁并探测设备
#   bash scripts/setup/restore.sh --no-install # 跳过安装，仍会写锁并探测设备
#   bash scripts/setup/restore.sh --submodules # 额外联网拉取框架源码编译依赖
#
# 使用随仓 wheel 需要 Linux x86_64 和 Python 3.12。请预装 CANN 与驱动，确认 npu-smi 可用。
# 恢复目标（本仓库 environment/ 下记录）：python 3.12 / torch 2.13.0+cpu /
#   torch-npu 2.13.0rc1 / tilelang 0.1.15 / CANN 9.2.1 / gcc 11.4.0

set -uo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/../.." && pwd)
FW="$ROOT/tilelang-mlir-ascend-950"
export WORK="${WORK:-$ROOT}"
export VENV="${VENV:-$WORK/venv-ascend950}"
export PY="${PY:-$VENV/bin/python}"

step() { printf '\n===== %s =====\n' "$*"; }
ok()   { printf '  [OK] %s\n' "$*"; }
warn() { printf '  [WARN] %s\n' "$*"; }
die()  { printf '\n[ABORT] %s\n' "$*"; exit 1; }

INSTALL=1
SUBMODULES=0
for a in "$@"; do
  case "$a" in
    --no-install)  INSTALL=0 ;;
    --submodules)  SUBMODULES=1 ;;
    -h|--help)     sed -n '2,10p' "$0"; exit 0 ;;
    *)             die "未知参数: $a" ;;
  esac
done

step "0/5 前置检查"
: "${ASCEND_RT_VISIBLE_DEVICES:?请先设置已分配的设备映射}"
command -v npu-smi >/dev/null 2>&1 || die "找不到 npu-smi：这不是装了 NPU 驱动的机器"
command -v python3 >/dev/null 2>&1 || die "找不到 python3"
ls -d /usr/local/Ascend/cann* >/dev/null 2>&1 || warn "未发现 /usr/local/Ascend/cann*，CANN 可能未安装"
ok "python3: $(python3 -V 2>&1)"
if [ -f "$ROOT/environment/versions.txt" ]; then
  echo "  ---- 本仓库记录的环境 ----"
  sed -n '1,20p' "$ROOT/environment/versions.txt" | sed 's/^/  /'
fi

step "1/5 依赖安装（setup.sh）"
if [ "$INSTALL" -eq 1 ]; then
  bash "$HERE/setup.sh" || die "setup.sh 失败，按上面报错修完再重跑"
else
  bash "$HERE/setup.sh" --no-install || die "setup.sh --no-install 失败"
fi

step "2/5 生成工具链锁（setup-framework.sh）"
if [ -f "$HERE/setup-framework.sh" ]; then
  bash "$HERE/setup-framework.sh" || die "工具链检查失败，请核对 environment/versions.txt 和本站 CANN 环境"
else
  die "缺少 setup-framework.sh"
fi

if [ "$SUBMODULES" -eq 1 ]; then
  step "3/5 拉取 3rdparty 子模块（源码编译框架时才需要）"
  T="$FW/3rdparty"
  mkdir -p "$T"
  [ -n "$(ls -A "$T/tvm" 2>/dev/null)" ] || \
    git clone --depth 1 https://github.com/TileLang/tvm "$T/tvm" || warn "tvm 拉取失败"
  [ -n "$(ls -A "$T/AscendNPU-IR" 2>/dev/null)" ] || \
    git clone --depth 1 https://gitcode.com/Ascend/AscendNPU-IR.git "$T/AscendNPU-IR" || warn "AscendNPU-IR 拉取失败"
  [ -n "$(ls -A "$T/AscendNPU-IR-Dev" 2>/dev/null)" ] || \
    git clone --depth 1 -b master https://gitcode.com/Ascend/AscendNPU-IR-Dev.git "$T/AscendNPU-IR-Dev" || warn "AscendNPU-IR-Dev 拉取失败"
else
  step "3/5 跳过 3rdparty（需要时加 --submodules）"
fi

step "4/5 校验与恢复记录一致"
if [ -f "$ROOT/environment/env-manifest.json" ]; then
  NEW=$(bash "$HERE/env-fingerprint.sh" 2>/dev/null | python3 -c 'import sys,json;print(json.load(sys.stdin)["details"]["fingerprint_sha256"])' 2>/dev/null)
  OLD=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["details"]["fingerprint_sha256"])' "$ROOT/environment/env-manifest.json" 2>/dev/null)
  echo "  记录指纹: ${OLD:-<读取失败>}"
  echo "  当前指纹: ${NEW:-<采集失败>}"
  if [ -n "${NEW:-}" ] && [ "$NEW" = "${OLD:-}" ]; then
    ok "记录的包版本与所采集文件的指纹一致"
  else
    warn "指纹不同：kernel 设计与代码可复用，但编译产物/性能数字必须在本机重做"
  fi
fi

step "5/5 完成"
cat <<EOF
仓库位置: $ROOT
工作目录: $WORK

下一步（加载本站 CANN 环境并确认有卡位后执行）:
  cd "$FW/examples/TileOPs"
  "$PY" -m pytest tests/ops/test_paged_kv_cache_write.py -q

启动迁移框架:
  cd "$FW"
  export TILEOPS_950PR_VENV="$VENV"
  export TILEOPS_950PR_CARDS="\${ASCEND_RT_VISIBLE_DEVICES:?请先设置分配的设备映射}"
  source .agents/platforms/toolchains/ascend/env-950pr.sh
  check_950pr && opencode

模型和数据集不在仓库里，见 $ROOT/archive/docs/ASSETS.md
EOF

#!/usr/bin/env bash
# 精度验收入口（04-一键验收/run_precision.sh 会调用本脚本）。
#
# fp8 量化算子的口径：NPU 反量化输出 vs **kernel 同规则量化**的 CPU golden
# （同 dtype / e4m3 对齐），3 次取最差，阈值取 MANIFEST 的 5e-2（不改）。
# 退出码 = 主脚本判定：0 通过 / 1 不通过（不通过时仍会写出 result.json 与根因）。
#
# 卡：默认 CARD=1（卡 0 在本次实测期间 92-97°C，超过 <=80°C 门禁；需要卡 0 时 CARD=0）。
set -uo pipefail
CARD="${CARD:-1}"
LANDING=/home/l00970450/advanced-compiler/team/lixing/work/landing
source "$HOME/env/activate-align.sh" >/dev/null 2>&1
export TILEOPS_ALIGN_DEVICES="$CARD" ASCEND_RT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH=/home/l00970450/advanced-compiler/team/lixing/work/tilelang-mlir-ascend/examples/TileOPs:${PYTHONPATH:-}
cd "$LANDING" || exit 2
python3 fp8_same_dtype_precision.py
rc=$?
python3 probe_fp8_rvec_run.py --update-result || true
exit "$rc"

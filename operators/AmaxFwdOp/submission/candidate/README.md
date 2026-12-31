# AmaxFwdOp · OpenTileIR · R35 对照版

**S3 开发实测，平均 MBU 80.278%。非连续输出的验收口径待确认。** 当前 [五例计时](../results.jsonl) 对应 [R35 复现说明](strided/README.md) 中的 `base`。前两例使用步长 256 的视图，后三例连续。未计入额外转连续的耗时。

先按下方脚本生成原始 `pipe8`，再在同一临时目录执行 [strided/build.py](strided/build.py) 和 [strided/replay.py](strided/replay.py)。仅运行下方脚本得到连续版。两版共用前端与原始编译步骤。

## 保留版 · 连续输出 pipe8

[连续版完整快照](https://github.com/Teeeio/advanced_compiler_agent/tree/c66bc7ba31bd3ea11c28f6a463f5a7323704f3f9/operators/AmaxFwdOp/submission) 保留 77.863% 的单轮实测、原环境和复现代码。以下说明只对应连续版。

本目录对应 950PR 开发实测 `du20261229022435/pipe8`。用 `amax.py` 的 Triton 前端、`lowering/` 下的算子专用编译步骤及本目录的五例测试程序共同复现。只加载前端会漏掉影响成绩的 LLVM IR 改写。

## 环境

从仓库根目录按[环境指南](../../../../docs/guides/opentile.md)准备已有 Linux 环境。使用有权限访问的工具链，仓库不包含其源码。实测构建记录为 OpenTileConverter `940c611c`（对应 OpenTileIR `8d78b1b`）、OpenTileAS `999069b7`（对应 OpenTileIR `81c3e61`）、LLVM `f6ded0be`。两个父项目各用自己锁定的子模块。Triton 3.6.0，后端 `opentile_ascend`。

设备 Ascend950PR_9579，驱动 25.7.rc1.10，CANN 各组件 9.2.0。Python、Torch 和 TileLang 版本见 [连续版环境](https://github.com/Teeeio/advanced_compiler_agent/blob/c66bc7ba31bd3ea11c28f6a463f5a7323704f3f9/operators/AmaxFwdOp/submission/environment.json)。先激活相应 Python 与 CANN 环境，按指南配置 `OT_HOME` 或激活外部工具链。只在分配给本任务、健康且空闲的一张可见卡上执行，程序使用逻辑设备 0。实测为未锁频的开发协议。

## 复现

以下命令从本仓根目录执行。脚本在临时目录内运行，保留计时原件，编译扩展仅在该子进程内生效。要求临时目录所在文件系统允许执行脚本。勿用 `python -O` 跳过编译匹配断言。

```bash
set -euo pipefail
ot=scripts/setup/opentile/ot.sh
bash "$ot" check
bash "$ot" run bash -euo pipefail <<'AMAX'
repo="$PWD"
src="$repo/operators/AmaxFwdOp/submission/candidate"
run="$(mktemp -d)"
echo "$run"
cp -R "$src/." "$run/"
ln -s "$repo/TileOPs-ascend950" "$run/base"
cd "$run"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 TRITON_ALWAYS_COMPILE=1 TRITON_STORE_BINARY_ONLY=0
export TRITON_INTERPRET=0 TRITON_COMPILE_ONLY=0 OPENTILE_COMPILE_ONLY=0
export OTAS_REAL="$(command -v opentileas)" CCEC_REAL="$(command -v ccec)"
test -x "$OTAS_REAL" && test -x "$CCEC_REAL" || exit 1
cp lowering/opentileas.py lowering/opentileas
chmod u+x lowering/opentileas lowering/emit.py
export PATH="$run/lowering:$PATH" OTAS_EXPERIMENT=pipe8 OTAS_LOG="$run/ir"
export TRITON_CACHE_DIR="$run/cache" TRITON_DUMP_DIR="$run/dump" TILELANG_CACHE_DIR="$run/native-cache"
python -Bu - <<'PY'
import json, runpy
from pathlib import Path
runpy.run_path("trial.py", run_name="__main__")
runpy.run_path("extra.py", run_name="__main__")
rows = [json.loads(x) for x in Path("results.jsonl").read_text().splitlines()]
assert len(rows) == 5
for line, row in zip(Path("precision/results.jsonl").read_text().splitlines(), rows, strict=True):
    proof = json.loads(line)
    ids = proof["stage_sha256"]
    p = json.loads((Path("ir") / ids["opentileir"] / "pass.json").read_bytes())
    assert row["case_id"] == proof["case_id"] and p["mode"] == "pipe8" and p["fused"] == 1
    assert p["npubin"] == ids["npubin"] == row["npubin_sha256"]
    print(row["case_id"], p["npubin"], row["mbu_pct"])
PY
AMAX
```

- `trial.py` 先运行 `verify.py`。验证随机输入和 NaN、无穷等边界输入，按输出逐项比较，容差为零，同位置 NaN 视为相等。随后用清单中的 5 例调用项目基准。另有 `extra.py` 的压力输入，不计时。
- 使用项目的刷新和 FFTS 解析逻辑。每例预热 3 次，计时 15 次，每次在窗口外清扫 1 GiB，检查每个窗口只有一个目标内核。记录在 `results.jsonl`，汇总在 `summary.json`。与[连续版原始样本](https://github.com/Teeeio/advanced_compiler_agent/blob/c66bc7ba31bd3ea11c28f6a463f5a7323704f3f9/operators/AmaxFwdOp/submission/results.jsonl)按用例核对参数、种子、输出、计时和设备二进制摘要，再比较性能。
- 编译扩展只针对本次五个图及 `pipe8` 模式。若图指纹、编译输入或设备二进制与记录不一致，先核对依赖版本与实际加载路径，再单独取证。其他试验模式不在复现范围内。

## 证据来源

连续版按实测归档补交。入口摘要为 `64fe42393a21a68300808f7e253f0e5e9fd6b83e1d1f3994554bd5f950a427bd`。五条计时记录原样保留。原环境记录移除了本机 Triton 路径，补入实测用例清单、批次及依据归档重建的多文件包摘要。该摘要用于核对提交包，运行时还独立记录了入口和逐例设备二进制摘要。

`lowering/opentileas.py` 为实测包装脚本的原文，复现时还原命令名。编译与算子源文件均保留原始字节。测试辅助文件 `manifest.py`、`timer.py` 各清理了文件末尾的两个空行，已核对语法树一致，原指纹见环境记录。新目录下的复现命令已做离线检查，未额外开卡重跑。

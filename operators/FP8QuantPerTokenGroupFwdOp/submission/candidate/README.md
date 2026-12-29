# FP8 分组量化复现说明

本次提交使用 Triton 前端和 OpenTileIR 后端。按 [`cases.json`](cases.json) 的顺序运行 5 个用例。**显式传入 `VARIANT=fold`**，直接调用 `FP8QuantFwdOp()` 会走 `native` 对照版本。提交名为 `FP8QuantPerTokenGroupFwdOp`，清单加载、绑定和种子生成使用 `FP8QuantFwdOp`。

## 环境和基座

[环境记录](../environment.json)对应 Ascend950PR_9579、驱动 25.7.rc1.10、CANN 全组件 9.2.0、Python 3.12.9（Clang 20.1.0）、Torch 2.13.0+cpu、torch-npu 2.13.0.rc1、TileLang 0.1.15、Triton 3.6.0。按[环境指南](../../../../docs/guides/opentile.md)激活获授权的工具链。运行前确认设备健康、仅一张获分配的空闲卡可见，程序使用逻辑设备 0。采样未锁频，未核实宿主机独占。

从仓库根目录执行。原测量使用[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950)中的 `benchmarks`、`workloads` 和 `src/tileops`，不叠加旧的 AscendNPU-IR 实现。浅克隆缺少该提交时，先取回对应历史。

```bash
set -euo pipefail
ot=scripts/setup/opentile/ot.sh
bash "$ot" check
bash "$ot" run bash -euo pipefail <<'FP8'
repo="$PWD"
src="$repo/operators/FP8QuantPerTokenGroupFwdOp/submission/candidate"
run="$(mktemp -d)"
echo "$run"
cp "$src"/{fp8_group.py,trial.py,timer.py,cases.json} "$run/"
git archive 43376c19a37a2e508d2741dd9140585365466ef1 TileOPs-ascend950/{src/tileops,benchmarks,workloads} | tar -xf - -C "$run"
cd "$run"
ln -s TileOPs-ascend950 base
unset PYTHONOPTIMIZE
export TRITON_ALWAYS_COMPILE=1 TRITON_STORE_BINARY_ONLY=0
export TRITON_INTERPRET=0 TRITON_COMPILE_ONLY=0 OPENTILE_COMPILE_ONLY=0
export TRITON_CACHE_DIR="$run/triton-cache" TILELANG_CACHE_DIR="$run/native-cache"
VARIANT=fold COUNT=5 python -Bu trial.py
FP8
```

首次运行先做正确性检查，再预热 3 次、采样 15 次。每次调用前清理 1 GiB 缓存并同步。复测对照时使用另一个空目录，将 `VARIANT` 改为 `native`，其余条件保持一致。不要把复测输出直接写回提交目录。

## 核验输出

- 检查 `summary.json` 的版本为 `fold`，共 5 例、75 个计时窗口。对照 `verify.jsonl` 和 `results.jsonl` 的用例、种子、双输出和 `npubin` 摘要。每窗只计一个 `_fp8_group_2d` 核。
- 逐例按声明字节数除以设备耗时均值和 1.6 TB/s，再取五例 MBU 的等权平均。保留每次采样，勿混合不同批次的最佳值。
- [实测记录](../results.jsonl)直接取自全量归档。内核、试验入口和用例清单保持原字节，`timer.py` 仅去除末尾两个空行。环境记录保留原内核指纹和计时器原始指纹，组合指纹由归档还原后计算。提交时去掉了本机路径，给用例标识补入提交算子名。
- [经验与瓶颈分析](../experience.md)中的极简对照使用固定缩放，只用于判断优化方向。复现本次成绩应运行完整量化。

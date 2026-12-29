# SSDChunkScanFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `chunks.py` | `30168a56ad1df5a16b5f3e43eed8c431c84a6bb6abf3a9475e52104b18d87709` | kernel |

来源：`src/tileops/_kernels/ascend/mamba/chunks.py`（旧 `_kernels` 布局快照）。
依赖：`tileops._kernels.mamba.call_spec`、`kernel_base`、`backend._registry`，TileLang Ascend 0.1.15（历史报告环境 0.1.16，需新环境复测）。
官方用例：4 例（mamba2-780m bf16/fp16、2p7b bf16、1p3b fp16）。
加载/复现：映射回包路径并注册后端后，在 `TileOPs-ascend950` 根目录运行官方 runner `--op SSDChunkScanFwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

# MoEGroupedGemmFP8FwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `grouped_gemm_fp8.py` | `6d915e40e5cb7161d1206d57c4ccfd29874fa7a6cc7e57a720f8d15d00dfa18b` | kernel |

来源：`TileOPs-ascend950` 开发树的 `src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py`（12-24 版快照；仓库现有文件为旧 C12 版）。
依赖：`tileops.backend.registry.register_kernel_type`、`tileops.kernels.buffer_utils.tensors_overlap`、`tileops.kernels.kernel_base`、`tileops.kernels.moe.call_spec`（`MGroupedGemmFP8Call`），TileLang Ascend 0.1.15。
官方用例：14 例（ds-v3 / qwen3-235b / kimi-k2 decode b64/b256 up/down + ds-v3-e8 up/down masked）。
加载/复现：用本 candidate 替换 `TileOPs-ascend950/src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py`，在仓库根目录运行官方 runner `--op MoEGroupedGemmFP8FwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果；catalog 原登记 liqianrui，本版实测更优并由评审决定归属。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

# MLADecodeWithKVCacheFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `mla_decode.py` | `a7f967cd5966550eea566643ca86a1f0d8dade0e4841b9e258cef53e18e9eeb4` | kernel |

来源：`TileOPs-ascend950` 开发树的 `src/tileops/kernels/ascend/attention/mla_decode.py`（12-25 版快照；仓库现有文件为旧 12-09 版）。
依赖：`tileops.backend.register_kernel_type`、`tileops.kernels.attention.call_spec`（`MLADecodeCall`、`MLADecodeFwdInterface`）、`tileops.kernels.kernel_base`、`tilelang.layout.make_ascend_compact_nz_layout`，TileLang Ascend 0.1.15。
官方用例：26 例（tp-b1/b2/b6/b64、b128-4k/8k/16k/32k、ds-v2/v3 4k/32k、serving/single-request）。
加载/复现：用本 candidate 替换 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/mla_decode.py`，在仓库根目录运行官方 runner `--op MLADecodeWithKVCacheFwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果；catalog 原登记 liqianrui。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

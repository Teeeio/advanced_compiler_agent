# GQADenseBwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `gqa_dense_bwd.py` | `fe326789814c14db8d4d8ea08707ce43486f070fcd625a2fe28b29a44bb59dc6` | entry |
| `gqa_dense_bwd_impl.py` | `46182ca51f4e4c3d38e56f894541640beacace82db6628578e210186ec453dbb` | kernel |

来源：`TileOPs-ascend950` 开发树的 `src/tileops/kernels/ascend/attention/gqa_dense_bwd.py` 与 `gqa_dense_bwd_impl.py`（c102i 版本快照；仓库现有 impl 为旧 C75 版）。
依赖：`tileops.kernels.attention.call_spec`（`AttentionCall`、`GQADenseBwdInterface`）、`tileops.backend.register_kernel_type`、`tileops.kernels.kernel_base`，TileLang Ascend 0.1.15。
官方用例：16 例（llama-8b/70b × short/long × GQA/MHA × fp16/bf16）。
加载/复现：用本 candidate 的 `gqa_dense_bwd_impl.py` 替换 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/gqa_dense_bwd_impl.py`，保留 `gqa_dense_bwd.py` 入口，再在仓库根目录运行官方 runner `--op GQADenseBwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果；catalog 原登记 liqianrui，本次提交更优实测版本并由评审决定归属。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

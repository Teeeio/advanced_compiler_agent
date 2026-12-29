# FP8LightningIndexerFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `fp8_lightning_indexer.py` | `61b7e060aacc90181640b01b260dcc070742c34d664d569aca97d01e5379b224` | kernel |

来源：`fp8_lightning_indexer.py` 即实验变体 `c18.py`（与旧交付 `kernel/optimized.py` 及新仓现有 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/fp8_lightning_indexer.py` 逐字节相同）。
依赖：`tileops.backend.register_kernel_type`、`tileops.kernels.attention.fp8_lightning_indexer` 的 call_spec/接口、`tileops.kernels.kernel_base`，TileLang Ascend 0.1.15。
官方用例：18 例（chunk-prefill / short-prefill / context-chunk / index-q2048·q4096 × ctx4096–131072 / ds-v32-decode-b1）。
加载/复现：保持仓库现有同名文件即可加载；在 `TileOPs-ascend950` 根目录运行官方 runner `--op FP8LightningIndexerFwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果；catalog 原登记 liqianrui，C18 与现有文件相同。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

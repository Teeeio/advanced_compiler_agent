# FusedTopKFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `fused_topk.py` | `585056379fca884877f301c99d2721c8590865bf659fd512173c2a383f29d015` | kernel |

来源：`src/tileops/_kernels/ascend/moe/fused_topk.py`（旧 `_kernels` 布局快照）。
依赖：`tileops._kernels.moe.call_spec`（`FusedTopKCall`）、`kernel_base`、`backend._registry`，TileLang Ascend 0.1.15。
官方用例：17 例（kimi-k2 / qwen3-235b / ds-v3 分组，含 bf16/fp16/fp32 与 bias）。
加载/复现：映射回包路径并注册后端后，在 `TileOPs-ascend950` 根目录运行 `python scripts/benchmark_ascend.py --owner <任务标识> --run-dir <新目录> --op FusedTopKFwdOp --verify-only`；正式计时加 `--clock-config`。
限制：本包 S1，未附官方逐例记录；历史数据为旧口径。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

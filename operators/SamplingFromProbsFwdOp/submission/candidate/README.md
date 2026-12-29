# SamplingFromProbsFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `draws.py` | `c467197a5dc4143401dbe5aed327704e70c7a4d21a55b31eac6e22701a811122` | kernel |
| `draw_reduce.py` | `0b9446aa966bfb1eecd1cf8c930c4a7dca8356aa8c735a5ac937425117498055` | kernel |
| `sampling_from_probs.py` | `b209936a33f7547577995e6f230d5f315d0e29bfdc03a93629c30b2784bb5547` | op wrapper |

来源：`src/tileops/_kernels/ascend/sampling/draws.py`、`draw_reduce.py` 与 `src/tileops/_ops/sampling/sampling_from_probs.py`（12-18 版快照，旧 `_kernels` 布局）。
依赖：同目录 `chain_prepare.py`（`_prepare_parallel`）、`tileops._kernels.sampling.call_spec`、`kernel_base`、`backend._registry`，TileLang Ascend 0.1.15。
官方用例：7 例（llama-8b-b1/b64/b256、qwen3-235b-b128、gpt-oss-120b-b64、ds-v3-b17、llama2-7b-b100）。
加载/复现：映射回包路径并注册后端后，在 `TileOPs-ascend950` 根目录运行官方 runner `--op SamplingFromProbsFwdOp --verify-only`，正式计时加 `--clock-config`。
限制：S1 候选未附本轮官方结果；历史数据为旧口径。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

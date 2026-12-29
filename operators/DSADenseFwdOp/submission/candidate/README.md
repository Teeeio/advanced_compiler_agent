# DSADenseFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `dsa_decode.py` | `3fc173833fe24093bc1f74cf4446dfa6b5251b203e6e05347032fd543daa0a25` | kernel |

来源：`src/tileops/_kernels/ascend/attention/dsa_decode.py`（旧 `_kernels` 布局快照）。
依赖：同仓 `nsa_common.calibrated_cube_blocks`、`tileops._kernels.attention.call_spec`（`DSADecodeCall`）、`tileops._kernels.kernel_base`，以及 TileLang Ascend 0.1.15。
官方用例：17 例（runner 注册名 `DSADecodeWithKVCacheFwdOp`），输入输出见冻结清单。
加载/复现：将本文件映射回对应包路径并安装 Ascend 后端入口后，在 `TileOPs-ascend950` 根目录运行官方 runner：`python scripts/benchmark_ascend.py --owner <任务标识> --run-dir <新目录> --op DSADecodeWithKVCacheFwdOp --verify-only`；正式计时需合规卡位与 `--clock-config`。
限制：当前包未提供本轮官方计时记录；历史数据来自旧峰值/旧 bench 口径。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

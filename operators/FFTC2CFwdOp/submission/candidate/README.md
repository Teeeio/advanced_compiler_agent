# FFTC2CFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `c2c.py` | `52147967cabe83b81d99ae4f20864574b479457f19238c91a992dd3e53e94cd8` | kernel |
| `_complex128.py` | `52d0918979127136b20edda7df8ac4ab0957c5b29b378d0a715974aa78bf8c41` | kernel dependency |

来源：`src/tileops/_kernels/ascend/fft/c2c.py` 与 `_complex128.py`（旧 `_kernels` 布局快照）。
依赖：同仓 `tileops._kernels.fft` 的 `FFTC2CCall/FFTC2CFwdInterface`、`kernel_base`、`backend._registry`，TileLang Ascend 0.1.15。
官方用例：10 例（8 个 complex64 + 2 个 complex128）。
加载/复现：映射回包路径并注册 Ascend 后端后，在 `TileOPs-ascend950` 根目录执行 `python scripts/benchmark_ascend.py --owner <任务标识> --run-dir <新目录> --op FFTC2CFwdOp --verify-only`，正式计时加 `--clock-config`。
限制：本包为 S1，未附官方逐例记录。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

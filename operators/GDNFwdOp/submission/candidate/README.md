# GDNFwdOp 候选实现说明（S1）

## 来源与范围

`candidate/` 为本轮筛选出的 **MFU/MBU 最优实测版本**源码快照（AscendNPU-IR 路线，950PR 旧 `_kernels` 命名空间开发树），文件与 SHA-256：

| 文件 | sha256 | 说明 |
|---|---|---|
| `gdn_chunked_vector64.py` | `195ede2c14c476b7cbd93d76ae87babf777785ba1c4257f930def10cbf617446` | kernel |
| `gdn_inverse64_gram.py` | `4b04051f84a8783d23b2e78f89eea3cbf517b7f9d18d029c3d94a23eecd68a3e` | kernel |
| `gdn_inverse64_gram_compact.py` | `4d92fc3e0788f645f113bca07e1dba2f7a6fdde5756f7e79b8d9b2019b20d4b3` | kernel |
| `gdn_pack64.py` | `8c5fc670318c70422a4843c29b943a64dfef0c8375c11a7d4c7867591037c3aa` | kernel |
| `gdn_pack_compact64.py` | `f8476907ae2af61777b03078fab06931f62b7edc747bd2d3d438c28c005e39b1` | kernel |
| `gdn_pack_group_reuse64.py` | `917b6fadf82fee0db9aa40ab24b3d07f5b3f111e7348b6699dfa3ebab1698a10` | kernel |
| `gdn_pack_vector64.py` | `9d8982ea546e6684cb49a46ddab283c6a8ec611c8a601e2ded61c874e2f91723` | kernel |
| `gdn_pipeline_vector64.py` | `96141d36a3368c9b1e05a61dc28bcaba1d9a90dff8fe8aa26159d2fa848377d5` | kernel |
| `gdn_sequential_vector_output.py` | `23258077344173c3f495aa673383ace5aa300358c6e2c060e4969ec028513737` | kernel |
| `gdn_weighted_wu_vector64.py` | `6d8b69a46b8ce2aef91164e22178eb098e8e5e0185c8fcfa6b4b8d2170577abe` | kernel |

来源：`src/tileops/_kernels/ascend/linear_attention/gdn_*.py` 10 个文件的 12-07 版快照（旧 `_kernels` 布局）。
依赖：同仓 `gdn.py` 的 `recurrent` 入口、`kernel_base`、`mamba/linear_attention` call_spec，TileLang Ascend 0.1.15。
官方用例：278 例（覆盖 prefill / decode / varlen / q35 各规格），本候选历史仅测 11 例。
加载/复现：将文件映射回 `_kernels/ascend/linear_attention/` 并注册后端后，运行官方 runner `--op GDNFwdOp --verify-only`；正式计时加 `--clock-config`。
限制：S1 候选无本轮官方结果；278 例大部分未测。

## 实测口径说明

本包按 S1 提交，只含实现；历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s、自写 bench 或旧框架口径，非本轮官方 3/15/1 GiB 记录）；本轮 S1 未附 results.jsonl。 本轮升级到 S2/S3/S4 前必须在符合新环境门槛（Python 3.12.9、CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1）的 950PR 上用官方 runner 重新验证和计时，不能用旧数字填写 `results.jsonl`。

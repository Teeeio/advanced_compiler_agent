# ChainSpeculativeSamplingFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：链式投机采样验证，输入 `draft_probs,draft_token_ids,target_probs,seed,offset`，输出 `output_token_ids,num_accepted`。

## 文件与入口

- `chain_sampling.py`：本算子入口 `chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset)` 及其 Triton 内核 `_chain_uniform`、`_pick_u_prep`、`_pick_u`；通过 `ops.py` 的 `ChainSpeculativeSamplingFwdOp`（staticmethod）适配层调用。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 7 例（`llama-8b-b16-n4`、`llama-8b-b64-n4`、`ds-v3-mtp-n1`、`ds-v3-mtp-n3`、`qwen3-235b-eagle-n5`、`llama-8b-b17-n8`、`llama2-7b-b256-n1`）全部 `verified`。官方校验使用 `Custom`（token 支持集与分布），记录中的 `max_abs_err`（31430～149203）是整数 token id 输出的逐元素绝对差，不是连续数值误差。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现，未做融合与性能优化，未测性能。

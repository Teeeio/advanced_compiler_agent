# MoEPermuteAlignFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MoEPermuteAlignFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 12 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MoEPermuteAlignFwdOp --describe`


### DeepSeek-V3 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t1` | block_size=64 · expert_ids 254 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 16199 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t32` | block_size=64 · expert_ids 257 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 16447 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t4096` | block_size=64 · expert_ids 765 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 48959 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t512` | block_size=64 · expert_ids 317 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 20287 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

### Kimi K2 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t1` | block_size=64 · expert_ids 380 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 24263 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t32` | block_size=64 · expert_ids 383 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 24511 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t4096` | block_size=64 · expert_ids 891 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 57023 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t512` | block_size=64 · expert_ids 443 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 28351 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t1` | block_size=64 · expert_ids 128 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 8135 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t32` | block_size=64 · expert_ids 131 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 8383 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t4096` | block_size=64 · expert_ids 639 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 40895 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512` | block_size=64 · expert_ids 191 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 12223 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

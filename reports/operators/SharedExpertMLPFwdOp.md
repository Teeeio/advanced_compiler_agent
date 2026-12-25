# SharedExpertMLPFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SharedExpertMLPFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 6 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SharedExpertMLPFwdOp --describe`


### DeepSeek-V3 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t32-bfloat16` | hidden_states 32×7168 bfloat16 · output 32×7168 bfloat16 · w_down 7168×2048 bfloat16 · w_gate_up 4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t32-float16` | hidden_states 32×7168 float16 · output 32×7168 float16 · w_down 7168×2048 float16 · w_gate_up 4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-t4096-bfloat16` | hidden_states 4096×7168 bfloat16 · output 4096×7168 bfloat16 · w_down 7168×2048 bfloat16 · w_gate_up 4096×7168 bfloat16 | — | 未提交 | — | — | — |

### GLM-4.5 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `glm45-t32-bfloat16` | hidden_states 32×5120 bfloat16 · output 32×5120 bfloat16 · w_down 5120×1536 bfloat16 · w_gate_up 3072×5120 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t1-bfloat16` | hidden_states 1×7168 bfloat16 · output 1×7168 bfloat16 · w_down 7168×18432 bfloat16 · w_gate_up 36864×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bfloat16` | hidden_states 512×7168 bfloat16 · output 512×7168 bfloat16 · w_down 7168×18432 bfloat16 · w_gate_up 36864×7168 bfloat16 | — | 未提交 | — | — | — |

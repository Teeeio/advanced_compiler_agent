# MoEExpertMLPFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MoEExpertMLPFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 11 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MoEExpertMLPFwdOp --describe`


### DeepSeek-V3 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-bfloat16` | activation=silu_and_mul · expert_input 4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 bfloat16 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-decode-float16` | activation=silu_and_mul · expert_input 4096×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 float16 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-prefill-bfloat16` | activation=silu_and_mul · expert_input 32768×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 bfloat16 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-prefill-float16` | activation=silu_and_mul · expert_input 32768×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 float16 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-decode-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · expert_input 256×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | — | 未提交 | — | — | — |
| `gpt-oss-120b-prefill-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · expert_input 16384×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | — | 未提交 | — | — | — |

### GPT-OSS-20B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-prefill-bfloat16` | activation=swigluoai · b_down 32×2880 bfloat16 · b_gate_up 32×5760 bfloat16 · expert_input 4096×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 · w_down 32×2880×2880 bfloat16 · w_gate_up 32×5760×2880 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-decode-bfloat16` | activation=silu_and_mul · expert_input 4096×4096 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 4096×4096 bfloat16 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-decode-float16` | activation=silu_and_mul · expert_input 4096×4096 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 4096×4096 float16 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | — | 未提交 | — | — | — |
| `qwen3-235b-prefill-bfloat16` | activation=silu_and_mul · expert_input 32768×4096 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 32768×4096 bfloat16 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-prefill-float16` | activation=silu_and_mul · expert_input 32768×4096 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 32768×4096 float16 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | — | 未提交 | — | — | — |

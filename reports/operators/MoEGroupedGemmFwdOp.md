# MoEGroupedGemmFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MoEGroupedGemmFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 17 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MoEGroupedGemmFwdOp --describe`


### DeepSeek-V3 · 0/9 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-down-bfloat16` | a 4096×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-decode-down-bfloat16-float32` | a 4096×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · out_dtype=float32 · output 4096×7168 float32 | — | 未提交 | — | — | — |
| `ds-v3-decode-mlp-up-bfloat16` | a 4096×7168 bfloat16 · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-decode-mlp-up-float16` | a 4096×7168 float16 · b 256×4096×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×4096 float16 | — | 未提交 | — | — | — |
| `ds-v3-decode-swiglu-bfloat16` | a 4096×7168 bfloat16 · activation=silu_and_mul · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×2048 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-ep8-masked-bfloat16` | a 32×128×7168 bfloat16 · b 32×4096×7168 bfloat16 · layout={'masked': {'max_m': 128}} · layout_metadata 32 int32 · output 32×128×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-prefill-down-bfloat16` | a 32768×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-prefill-mlp-up-bfloat16` | a 32768×7168 bfloat16 · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-prefill-swiglu-bfloat16` | a 32768×7168 bfloat16 · activation=silu_and_mul · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×2048 bfloat16 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-t4096-down-bfloat16` | a 16384×2880 bfloat16 · b 128×2880×2880 bfloat16 · bias 128×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 | — | 未提交 | — | — | — |
| `gpt-oss-120b-t4096-up-bfloat16` | a 16384×2880 bfloat16 · activation=swigluoai · b 128×5760×2880 bfloat16 · bias 128×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 | — | 未提交 | — | — | — |
| `gpt-oss-120b-t64-down-bfloat16` | a 256×2880 bfloat16 · b 128×2880×2880 bfloat16 · bias 128×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 | — | 未提交 | — | — | — |
| `gpt-oss-120b-t64-up-bfloat16` | a 256×2880 bfloat16 · activation=swigluoai · b 128×5760×2880 bfloat16 · bias 128×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 | — | 未提交 | — | — | — |

### GPT-OSS-20B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-t1024-down-bfloat16` | a 4096×2880 bfloat16 · b 32×2880×2880 bfloat16 · bias 32×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 | — | 未提交 | — | — | — |
| `gpt-oss-20b-t1024-up-bfloat16` | a 4096×2880 bfloat16 · activation=swigluoai · b 32×5760×2880 bfloat16 · bias 32×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-30B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-decode-bfloat16` | a 8×2048 bfloat16 · b 16×1536×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 16 int32 · output 8×1536 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-30b-ep8-routed256-bfloat16` | a 256×2048 bfloat16 · b 16×1536×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 16 int32 · output 256×1536 bfloat16 | — | 未提交 | — | — | — |

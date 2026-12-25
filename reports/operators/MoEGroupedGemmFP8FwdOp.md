# MoEGroupedGemmFP8FwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MoEGroupedGemmFP8FwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 14 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MoEGroupedGemmFP8FwdOp --describe`


### DeepSeek-V3 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-dec-b256-down` | a 32×256×2048 float8_e4m3fn · a_scale 32×256×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b256-up` | a 32×256×7168 float8_e4m3fn · a_scale 32×256×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b64-down` | a 32×64×2048 float8_e4m3fn · a_scale 32×64×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b64-up` | a 32×64×7168 float8_e4m3fn · a_scale 32×64×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-e8-down-masked` | a 8×128×2048 float8_e4m3fn · a_scale 8×128×16 float32 · b 8×7168×2048 float8_e4m3fn · b_scale 8×56×16 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-e8-up-masked` | a 8×128×7168 float8_e4m3fn · a_scale 8×128×56 float32 · b 8×4096×7168 float8_e4m3fn · b_scale 8×32×56 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×4096 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-dec-b256-down` | a 48×256×2048 float8_e4m3fn · a_scale 48×256×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b256-up` | a 48×256×7168 float8_e4m3fn · a_scale 48×256×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b64-down` | a 48×64×2048 float8_e4m3fn · a_scale 48×64×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b64-up` | a 48×64×7168 float8_e4m3fn · a_scale 48×64×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×4096 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-dec-b256-down` | a 16×256×1536 float8_e4m3fn · a_scale 16×256×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b256-up` | a 16×256×4096 float8_e4m3fn · a_scale 16×256×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×3072 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b64-down` | a 16×64×1536 float8_e4m3fn · a_scale 16×64×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b64-up` | a 16×64×4096 float8_e4m3fn · a_scale 16×64×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×3072 bfloat16 | — | 未提交 | — | — | — |

# PagedKVCacheWriteFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/PagedKVCacheWriteFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py PagedKVCacheWriteFwdOp --describe`


### GPT-OSS-120B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-bfloat16-bfloat16` | k 256×8×64 bfloat16 · k_pages 4096×16×8×64 bfloat16 · slot_mapping 256 int64 · v 256×8×64 bfloat16 · v_pages 4096×16×8×64 bfloat16 | — | 未提交 | — | — | — |

### Llama 8B · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16-bfloat16` | k 64×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 64 int64 · v 64×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-decode-float16-float16` | k 64×8×128 float16 · k_pages 4096×16×8×128 float16 · slot_mapping 64 int64 · v 64×8×128 float16 · v_pages 4096×16×8×128 float16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-bfloat16-bfloat16` | k 8192×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 8192 int64 · v 8192×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | — | 未提交 | — | — | — |

### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `odd-tokens-and-page-float16-float16` | k 7×2×64 float16 · k_pages 5×7×2×64 float16 · slot_mapping 7 int64 · v 7×2×64 float16 · v_pages 5×7×2×64 float16 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-fp8-bfloat16-float8_e4m3fn` | k 4096×4×128 bfloat16 · k_pages 4096×16×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 4096 int64 · v 4096×4×128 bfloat16 · v_pages 4096×16×4×128 float8_e4m3fn · v_scale 1 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-fp8-fp16-float16-float8_e4m3fn` | k 1024×4×128 float16 · k_pages 512×32×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 1024 int64 · v 1024×4×128 float16 · v_pages 512×32×4×128 float8_e4m3fn · v_scale 1 float32 | — | 未提交 | — | — | — |

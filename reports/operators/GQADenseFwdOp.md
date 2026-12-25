# GQADenseFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GQADenseFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 29 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GQADenseFwdOp --describe`


### 通用场景 · 0/16 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `falcon-7b-2k-bfloat16` | is_causal=True · k 32×2048×1×64 bfloat16 · o 32×1×71×64 bfloat16 · pos_encoding_mode=none · q 32×1×71×64 bfloat16 · rope_layout=neox · v 32×2048×1×64 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `gemma-2b-8k-b16-bfloat16` | is_causal=True · k 16×8192×1×256 bfloat16 · o 16×1×8×256 bfloat16 · pos_encoding_mode=none · q 16×1×8×256 bfloat16 · rope_layout=neox · v 16×8192×1×256 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `gemma-2b-8k-b16-float16` | is_causal=True · k 16×8192×1×256 float16 · o 16×1×8×256 float16 · pos_encoding_mode=none · q 16×1×8×256 float16 · rope_layout=neox · v 16×8192×1×256 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `gemma-2b-8k-bs1-bfloat16` | is_causal=True · k 1×8192×1×256 bfloat16 · o 1×1×8×256 bfloat16 · pos_encoding_mode=none · q 1×1×8×256 bfloat16 · rope_layout=neox · v 1×8192×1×256 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `gemma-2b-8k-bs1-float16` | is_causal=True · k 1×8192×1×256 float16 · o 1×1×8×256 float16 · pos_encoding_mode=none · q 1×1×8×256 float16 · rope_layout=neox · v 1×8192×1×256 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-32k-bfloat16` | is_causal=True · k 4×32768×8×128 bfloat16 · o 4×1×64×128 bfloat16 · pos_encoding_mode=none · q 4×1×64×128 bfloat16 · rope_layout=neox · v 4×32768×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-32k-float16` | is_causal=True · k 4×32768×8×128 float16 · o 4×1×64×128 float16 · pos_encoding_mode=none · q 4×1×64×128 float16 · rope_layout=neox · v 4×32768×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-4k-bfloat16` | is_causal=True · k 16×4096×8×128 bfloat16 · o 16×1×64×128 bfloat16 · pos_encoding_mode=none · q 16×1×64×128 bfloat16 · rope_layout=neox · v 16×4096×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-4k-float16` | is_causal=True · k 16×4096×8×128 float16 · o 16×1×64×128 float16 · pos_encoding_mode=none · q 16×1×64×128 float16 · rope_layout=neox · v 16×4096×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `prefill-rope-bfloat16` | is_causal=True · k 1×1792×2×128 bfloat16 · o 1×256×8×128 bfloat16 · pos_encoding_mode=rope · q 1×256×8×128 bfloat16 · rope_cos 1792×32 bfloat16 · rope_layout=neox · rope_sin 1792×32 bfloat16 · rotary_dim=64 · v 1×1792×2×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `prefill-rope-float16` | is_causal=True · k 1×1792×2×128 float16 · o 1×256×8×128 float16 · pos_encoding_mode=rope · q 1×256×8×128 float16 · rope_cos 1792×32 float16 · rope_layout=neox · rope_sin 1792×32 float16 · rotary_dim=64 · v 1×1792×2×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `prefill-scaled-float8_e4m3fn-float16` | is_causal=True · k 1×1792×2×128 float8_e4m3fn · k_scale 1×2 float32 · o 1×256×8×128 float16 · out_dtype=float16 · pos_encoding_mode=none · q 1×256×8×128 float8_e4m3fn · q_scale 1×2 float32 · rope_layout=neox · v 1×1792×2×128 float8_e4m3fn · v_scale 1×2 float32 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-8b-chunked-b8-bfloat16` | is_causal=True · k 8×2048×8×128 bfloat16 · o 8×128×32×128 bfloat16 · pos_encoding_mode=none · q 8×128×32×128 bfloat16 · rope_layout=neox · v 8×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-8b-chunked-prefill-bfloat16` | is_causal=True · k 1×2048×8×128 bfloat16 · o 1×128×32×128 bfloat16 · pos_encoding_mode=none · q 1×128×32×128 bfloat16 · rope_layout=neox · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `starcoder-8k-float16` | is_causal=True · k 16×8192×1×128 float16 · o 16×1×48×128 float16 · pos_encoding_mode=none · q 16×1×48×128 float16 · rope_layout=neox · v 16×8192×1×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `starcoderbase-3b-8k-bfloat16` | is_causal=True · k 16×8192×1×128 bfloat16 · o 16×1×22×128 bfloat16 · pos_encoding_mode=none · q 16×1×22×128 bfloat16 · rope_layout=neox · v 16×8192×1×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

### Llama 8B · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-32k-bfloat16` | is_causal=True · k 8×32768×8×128 bfloat16 · o 8×1×32×128 bfloat16 · pos_encoding_mode=none · q 8×1×32×128 bfloat16 · rope_layout=neox · v 8×32768×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-32k-float16` | is_causal=True · k 8×32768×8×128 float16 · o 8×1×32×128 float16 · pos_encoding_mode=none · q 8×1×32×128 float16 · rope_layout=neox · v 8×32768×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-4k-bfloat16` | is_causal=True · k 32×4096×8×128 bfloat16 · o 32×1×32×128 bfloat16 · pos_encoding_mode=none · q 32×1×32×128 bfloat16 · rope_layout=neox · v 32×4096×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-4k-float16` | is_causal=True · k 32×4096×8×128 float16 · o 32×1×32×128 float16 · pos_encoding_mode=none · q 32×1×32×128 float16 · rope_layout=neox · v 32×4096×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-softcap-float16` | is_causal=True · k 32×4096×8×128 float16 · o 32×1×32×128 float16 · pos_encoding_mode=none · q 32×1×32×128 float16 · rope_layout=neox · softcap=50.0 · v 32×4096×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

### Qwen3-30B · 0/8 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-128k-float16` | is_causal=True · k 1×131072×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×131072×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-16k-float16` | is_causal=True · k 1×16384×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×16384×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-1k-float16` | is_causal=True · k 1×1024×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×1024×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-256k-float16` | is_causal=True · k 1×262144×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×262144×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-32k-float16` | is_causal=True · k 1×32768×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×32768×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-4k-float16` | is_causal=True · k 1×4096×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×4096×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-64k-float16` | is_causal=True · k 1×65536×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×65536×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `qwen3-30b-8k-float16` | is_causal=True · k 1×8192×4×128 float16 · o 1×1×32×128 float16 · pos_encoding_mode=none · q 1×1×32×128 float16 · rope_layout=neox · v 1×8192×4×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

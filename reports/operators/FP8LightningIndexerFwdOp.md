# FP8LightningIndexerFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/FP8LightningIndexerFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 18 例 · 平均 MFU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py FP8LightningIndexerFwdOp --describe`


### 通用场景 · 0/17 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `chunk-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 bfloat16 · index_q 1×8192×32×64 bfloat16 · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `chunk-prefill-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `chunk-prefill-kscale-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `context-chunk-bfloat16` | clean_logits=True · cu_seqlen_ke 3072 int32 · cu_seqlen_ks 3072 int32 · index_k 1×8192×1×64 bfloat16 · index_q 1×3072×32×64 bfloat16 · logits 1×3072×8192×1 float32 · weights 3072×32 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×131072×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×16384×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×32768×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×4096×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×65536×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×8192×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×131072×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×16384×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×32768×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×4096×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×65536×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×8192×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `short-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×2048×1×64 bfloat16 · index_q 1×2048×32×64 bfloat16 · logits 1×2048×2048×1 float32 · weights 2048×32 float32 | — | 未提交 | — | — | — |

### DeepSeek-V3.2 · 0/1 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-decode-b1-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 1 int32 · cu_seqlen_ks 1 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×1×64×128 float8_e4m3fn · logits 1×1×16384×1 float32 · weights 1×64 float32 | — | 未提交 | — | — | — |

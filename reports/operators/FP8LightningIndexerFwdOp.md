# FP8LightningIndexerFwdOp

[项目进度](../README.md) · [提交材料 afae6b9d](https://github.com/Teeeio/advanced_compiler_agent/tree/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission) · 2026-12-31

[![FP8LightningIndexerFwdOp · MFU 与用例覆盖](../versions/FP8LightningIndexerFwdOp/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f.svg)](../versions/FP8LightningIndexerFwdOp/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f.svg)

**自动摘录**　本轮　保留 #181 的 18 例正确性与原始计时，按 FP8 Cube 标称峰值复算，平均 MFU 55.263% · 下一步　分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略

**MFU 口径更正**　沿用原始逐例耗时、FLOPs 和正确性记录。以该型号的 FP8 Cube 标称峰值 756 TFLOP/s 重新归一化，原分母为 378.4704 TFLOP/s，原平均 MFU 为 110.390%。本次离线重算，未重新测量。 [原始样本](https://github.com/Teeeio/advanced_compiler_agent/blob/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission/results.jsonl) · [实测环境](https://github.com/Teeeio/advanced_compiler_agent/blob/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission/environment.json) · [华为 950PR 技术规格](https://www.hiascend.com/zh/hardware/processor)

**S3 性能优化 · 待技术复核** · 负责人 liqianrui · AscendNPU-IR

**本轮验证**　共 18 例，正确性通过 18 例。

**平均 MFU 55.263%**，距 90% 目标还差 34.737 个百分点。

已测 18 例中，0 例的 MFU 达到 90%。最低的两例依次为 `chunk-prefill-bfloat16`（1.403%）、`chunk-prefill-float8_e4m3fn`（1.467%）。

**下一步**　分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略。

**提交说明**　保留 #181 的 18 例正确性与原始计时，按 FP8 Cube 标称峰值复算，平均 MFU 55.263%。

[本路线历史最佳 55.263%](https://github.com/Teeeio/advanced_compiler_agent/commit/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 17/17 · MFU 58.305%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `chunk-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 bfloat16 · index_q 1×8192×32×64 bfloat16 · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 8.458 | tileops | 830.202 | 1.403% | -88.597 |
| `chunk-prefill-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 6 | tileops | 794.388 | 1.467% | -88.533 |
| `chunk-prefill-kscale-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 0.0001144 | tileops | 752.491 | 1.548% | -88.452 |
| `context-chunk-bfloat16` | clean_logits=True · cu_seqlen_ke 3072 int32 · cu_seqlen_ks 3072 int32 · index_k 1×8192×1×64 bfloat16 · index_q 1×3072×32×64 bfloat16 · logits 1×3072×8192×1 float32 · weights 3072×32 float32 | 8.786 | tileops | 375.777 | 30.174% | -59.826 |
| `index-q2048-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×131072×1 float32 · weights 2048×64 float32 | 0.000267 | tileops | 7775.770 | 75.102% | -14.898 |
| `index-q2048-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×16384×1 float32 · weights 2048×64 float32 | 0.0001907 | tileops | 847.757 | 81.362% | -8.638 |
| `index-q2048-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×32768×1 float32 · weights 2048×64 float32 | 0.0002174 | tileops | 1811.631 | 78.684% | -11.316 |
| `index-q2048-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×4096×1 float32 · weights 2048×64 float32 | 0.000206 | tileops | 183.620 | 75.138% | -14.862 |
| `index-q2048-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×65536×1 float32 · weights 2048×64 float32 | 0.0002213 | tileops | 3873.893 | 74.780% | -15.220 |
| `index-q2048-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×8192×1 float32 · weights 2048×64 float32 | 0.0001755 | tileops | 398.736 | 80.729% | -9.271 |
| `index-q4096-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×131072×1 float32 · weights 4096×64 float32 | 0.000267 | tileops | 14139.679 | 81.950% | -8.050 |
| `index-q4096-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×16384×1 float32 · weights 4096×64 float32 | 0.0001984 | tileops | 1605.497 | 80.196% | -9.804 |
| `index-q4096-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×32768×1 float32 · weights 4096×64 float32 | 0.0002441 | tileops | 3407.924 | 80.957% | -9.043 |
| `index-q4096-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×4096×1 float32 · weights 4096×64 float32 | 0.0002403 | tileops | 249.261 | 73.807% | -16.193 |
| `index-q4096-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×65536×1 float32 · weights 4096×64 float32 | 0.0002289 | tileops | 7004.102 | 81.407% | -8.593 |
| `index-q4096-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×8192×1 float32 · weights 4096×64 float32 | 0.0001984 | tileops | 680.965 | 81.036% | -8.964 |
| `short-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×2048×1×64 bfloat16 · index_q 1×2048×32×64 bfloat16 · logits 1×2048×2048×1 float32 · weights 2048×32 float32 | 9.076 | tileops | 101.739 | 11.435% | -78.565 |

### DeepSeek-V3.2 · 性能已测 1/1 · MFU 3.566%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-decode-b1-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 1 int32 · cu_seqlen_ks 1 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×1×64×128 float8_e4m3fn · logits 1×1×16384×1 float32 · weights 1×64 float32 | 0.0001068 | tileops | 10.074 | 3.566% | -86.434 |

## 提交者的分析与经验

[查看原提交的分析与历史口径](https://github.com/Teeeio/advanced_compiler_agent/blob/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission/experience.md)

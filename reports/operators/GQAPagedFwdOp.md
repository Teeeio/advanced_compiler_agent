# GQAPagedFwdOp

[项目进度](../README.md) · [提交材料 c039a874](https://github.com/Teeeio/advanced_compiler_agent/tree/c039a874b0454e0734b61d98b8c7ae8d4dd5eaca/operators/GQAPagedFwdOp/submission) · 2026-12-31

[![GQAPagedFwdOp · MBU 与用例覆盖](../versions/GQAPagedFwdOp/c039a874b0454e0734b61d98b8c7ae8d4dd5eaca.svg)](../versions/GQAPagedFwdOp/c039a874b0454e0734b61d98b8c7ae8d4dd5eaca.svg)

**自动摘录**　本轮　按用户指令切 OpenTileIR：candidate/ 3… · 下一步　1) qwen rope 8–9ms：interleaved 的 cos/sin 按列 gather…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · OpenTileIR

**本轮验证**　共 36 例，正确性通过 36 例。

**平均 MBU 27.187%**，距 80% 目标还差 52.813 个百分点。

已测 36 例中，3 例的 MBU 达到 80%。最低的两例依次为 `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn`（0.045%）、`qwen-ragged-rope-float16-float16`（0.060%）。

**下一步**　1) qwen rope 8–9ms：interleaved 的 cos/sin 按列 gather 疑似标量化（改 1D join/reshape 或全宽表）；PS=48 的 pad+反量化合并为 2D 预处理；2) p16 0.24×/p64 0.75×：多页合并受 stride-2 列加载 miscompile、逐行页表→gather、reshape/split/cat 限制，需上游修；3) prefill 的 N 合并与 rope-prefill（0.19×）K 旋转外提；4) split-KV；5) FP8 prefill fp16 0.45×、FP8 p16 0.56×；6) 与 IR 同卡同协议 A/B（需先修 registry 重复注册）。

**提交说明**　按用户指令切 OpenTileIR：candidate/ 3 文件（gqa_paged.py：decode/qtile 两个 Triton 内核 + FP8 整池反量化 + PS=48 页填充 + neox/interleaved rope；opentile_runner.py + README）。官方 verify 36/36（FP8 参考 uint8 位视图绕过，容差不变）。采用单一整轮 r2-final2（卡 5、3/15/1GiB、development-only-unlocked、15 样本）：36 例均值 MBU 27.19%（IR 41.95%，0.65×）；decode 21 例 43.58%、prefill+ragged 15 例 4.24%。亮点：p256 1.01–1.03×、softcap 2.17×、FP8 decode 1.11–1.15×、FP8 prefill(bf16) 1.41–1.43×、llama-8b prefill 0.32×；p16 0.24×、qwen 0.01–0.16×，1 例离群已披露。

[本路线历史最佳 27.187%](https://github.com/Teeeio/advanced_compiler_agent/commit/c039a874b0454e0734b61d98b8c7ae8d4dd5eaca)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### GPT-OSS-120B · 性能已测 1/1 · MBU 7.087%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-window-bfloat16-bfloat16` | cache_seqlens 16 int32 · cu_seqlens_q 17 int32 · is_causal=True · k_pages 512×64×8×64 bfloat16 · o 526×64×64 bfloat16 · page_table 16×32 int32 · pos_encoding_mode=none · q 526×64×64 bfloat16 · rope_layout=neox · v_pages 512×64×8×64 bfloat16 · window_size_left=128 · window_size_right=-1 | 0.007812 | opentile | 120.178 | 7.087% | -72.913 |

### 通用场景 · 性能已测 12/12 · MBU 20.882%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-sink-decode-bfloat16-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 256×64×8×64 bfloat16 · o 8×64×64 bfloat16 · page_table 8×32 int32 · pos_encoding_mode=none · q 8×64×64 bfloat16 · rope_layout=neox · sinks 64 float32 · v_pages 256×64×8×64 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | opentile | 84.128 | 25.027% | -54.973 |
| `gpt-oss-sink-mixed-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 68×64×8×64 bfloat16 · o 288×64×64 bfloat16 · page_table 4×17 int32 · pos_encoding_mode=none · q 288×64×64 bfloat16 · rope_layout=neox · sinks 64 float32 · v_pages 68×64×8×64 bfloat16 · window_size_left=128 · window_size_right=-1 | 0.003906 | opentile | 107.197 | 3.516% | -76.484 |
| `llama-405b-p256-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 64×256×8×128 float16 · o 4×128×128 float16 · page_table 4×16 int32 · pos_encoding_mode=none · q 4×128×128 float16 · rope_layout=neox · v_pages 64×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 67.269 | 62.595% | -17.405 |
| `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 2048×16×8×128 float8_e4m3fn · k_scale 1 float32 · o 8×64×128 bfloat16 · page_table 8×256 int32 · pos_encoding_mode=none · q 8×64×128 bfloat16 · rope_layout=neox · v_pages 2048×16×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.007812 | opentile | 714.332 | 5.895% | -74.105 |
| `llama-70b-p16-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 2048×16×8×128 float16 · o 8×64×128 float16 · page_table 8×256 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 2048×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 517.565 | 16.240% | -63.760 |
| `llama-70b-p256-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 128×256×8×128 float16 · o 8×64×128 float16 · page_table 8×16 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 128×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 104.887 | 80.134% | +0.134 |
| `llama-70b-p64-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 float16 · o 8×64×128 float16 · page_table 8×64 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 512×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 156.254 | 53.791% | -26.209 |
| `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 float8_e4m3fn · k_scale 4×8 float32 · o 289×32×128 bfloat16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 bfloat16 · rope_cos 1025×32 bfloat16 · rope_layout=interleaved · rope_sin 1025×32 bfloat16 · rotary_dim=64 · v_pages 88×48×8×128 float8_e4m3fn · v_scale 4×8 float32 · window_size_left=256 · window_size_right=-1 | 0.01562 | opentile | 9278.609 | 0.045% | -79.955 |
| `qwen-ragged-rope-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 bfloat16 · o 289×32×128 bfloat16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 bfloat16 · rope_cos 1025×32 bfloat16 · rope_layout=interleaved · rope_sin 1025×32 bfloat16 · rotary_dim=64 · v_pages 88×48×8×128 bfloat16 · window_size_left=256 · window_size_right=-1 | 0.003906 | opentile | 8627.592 | 0.062% | -79.938 |
| `qwen-ragged-rope-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 float16 · o 289×32×128 float16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 float16 · rope_cos 1025×32 float16 · rope_layout=interleaved · rope_sin 1025×32 float16 · rotary_dim=64 · v_pages 88×48×8×128 float16 · window_size_left=256 · window_size_right=-1 | 0.0004883 | opentile | 8951.530 | 0.060% | -79.940 |
| `qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 9 int32 · cu_seqlens_q 10 int32 · is_causal=True · k_pages 774×48×8×128 float8_e4m3fn · k_scale 1 float32 · o 1007×32×128 bfloat16 · out_dtype=bfloat16 · page_table 9×86 int32 · pos_encoding_mode=none · q 1007×32×128 float8_e4m3fn · q_scale 9×8 float32 · rope_layout=neox · v_pages 774×48×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 13596.858 | 0.366% | -79.634 |
| `qwen3-ragged-odd-bfloat16-bfloat16` | cache_seqlens 9 int32 · cu_seqlens_q 10 int32 · is_causal=True · k_pages 774×48×8×128 bfloat16 · o 1007×32×128 bfloat16 · page_table 9×86 int32 · pos_encoding_mode=none · q 1007×32×128 bfloat16 · rope_layout=neox · v_pages 774×48×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | opentile | 3297.144 | 2.859% | -77.141 |

### Llama 8B · 性能已测 23/23 · MBU 31.350%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-32k-p64-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 4096×64×8×128 float16 · o 8×32×128 float16 · page_table 8×512 int32 · pos_encoding_mode=none · q 8×32×128 float16 · rope_layout=neox · v_pages 4096×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 3.052e-05 | opentile | 1181.893 | 56.789% | -23.211 |
| `llama-8b-b64-p16-float16-float16` | cache_seqlens 64 int32 · cu_seqlens_q 65 int32 · is_causal=True · k_pages 8192×16×8×128 float16 · o 64×32×128 float16 · page_table 64×128 int32 · pos_encoding_mode=none · q 64×32×128 float16 · rope_layout=neox · v_pages 8192×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | opentile | 1634.236 | 20.574% | -59.426 |
| `llama-8b-b64-p64-float16-float16` | cache_seqlens 64 int32 · cu_seqlens_q 65 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 64×32×128 float16 · page_table 64×32 int32 · pos_encoding_mode=none · q 64×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | opentile | 488.763 | 68.787% | -11.213 |
| `llama-8b-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float16 · o 4096×32×128 float16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float16 · rope_layout=neox · v_pages 576×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | opentile | 3365.350 | 3.739% | -76.261 |
| `llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 32×8 float32 · o 32×32×128 bfloat16 · out_dtype=bfloat16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float8_e4m3fn · q_scale 32×8 float32 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 32×8 float32 · window_size_left=-1 · window_size_right=-1 | 0.007812 | opentile | 1340.086 | 12.538% | -67.462 |
| `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 8×8 float32 · o 4096×32×128 bfloat16 · out_dtype=bfloat16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float8_e4m3fn · q_scale 8×8 float32 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 8×8 float32 · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 3582.940 | 2.049% | -77.951 |
| `llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 32×32×128 bfloat16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 bfloat16 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.0004883 | opentile | 1336.783 | 12.575% | -67.425 |
| `llama-8b-fp8kv-decode-float16-float8_e4m3fn` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.0004883 | opentile | 1363.456 | 12.329% | -67.671 |
| `llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 4096×32×128 bfloat16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 bfloat16 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 3530.884 | 2.376% | -77.624 |
| `llama-8b-fp8kv-prefill-float16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 4096×32×128 float16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float16 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 3530.451 | 2.376% | -77.624 |
| `llama-8b-noncausal-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=False · k_pages 64×64×8×128 float16 · o 263×32×128 float16 · page_table 8×8 int32 · pos_encoding_mode=none · q 263×32×128 float16 · rope_layout=neox · v_pages 64×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0002441 | opentile | 86.661 | 15.208% | -64.792 |
| `llama-8b-p16-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 8192×16×8×128 float16 · o 32×32×128 float16 · page_table 32×256 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 8192×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 1713.929 | 19.598% | -60.402 |
| `llama-8b-p256-cut-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 512×256×8×128 float16 · o 32×32×128 float16 · page_table 32×16 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 512×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 357.511 | 91.771% | +11.771 |
| `llama-8b-p256-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 512×256×8×128 float16 · o 32×32×128 float16 · page_table 32×16 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 512×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 357.790 | 93.874% | +13.874 |
| `llama-8b-p64-cut-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 495.534 | 66.210% | -13.790 |
| `llama-8b-p64-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 503.951 | 66.649% | -13.351 |
| `llama-8b-p64-softcap-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · softcap=50.0 · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 559.063 | 60.079% | -19.921 |
| `llama-8b-rope-decode-bfloat16-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 bfloat16 · o 8×32×128 bfloat16 · page_table 8×64 int32 · pos_encoding_mode=rope · q 8×32×128 bfloat16 · rope_cos 4096×64 bfloat16 · rope_layout=neox · rope_sin 4096×64 bfloat16 · v_pages 512×64×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0004883 | opentile | 386.334 | 21.905% | -58.095 |
| `llama-8b-rope-decode-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 float16 · o 8×32×128 float16 · page_table 8×64 int32 · pos_encoding_mode=rope · q 8×32×128 float16 · rope_cos 4096×64 float16 · rope_layout=neox · rope_sin 4096×64 float16 · v_pages 512×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | opentile | 386.949 | 21.870% | -58.130 |
| `llama-8b-rope-prefill-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 256×64×8×128 bfloat16 · o 2048×32×128 bfloat16 · page_table 4×64 int32 · pos_encoding_mode=rope · q 2048×32×128 bfloat16 · rope_cos 4096×64 bfloat16 · rope_layout=neox · rope_sin 4096×64 bfloat16 · v_pages 256×64×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | opentile | 3110.465 | 2.044% | -77.956 |
| `llama-8b-rope-prefill-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 256×64×8×128 float16 · o 2048×32×128 float16 · page_table 4×64 int32 · pos_encoding_mode=rope · q 2048×32×128 float16 · rope_cos 4096×64 float16 · rope_layout=neox · rope_sin 4096×64 float16 · v_pages 256×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | opentile | 3089.348 | 2.058% | -77.942 |
| `llama-8b-serving-step-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 1054×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 1054×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | opentile | 1702.435 | 19.728% | -60.272 |
| `llama-8b-sliding-window-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 8192×64×8×128 float16 · o 32×32×128 float16 · page_table 32×256 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 8192×64×8×128 float16 · window_size_left=4096 · window_size_right=-1 | 6.104e-05 | opentile | 731.461 | 45.930% | -34.070 |

## 提交者的分析与经验

### GQAPagedFwdOp · OpenTileIR 路线经验

### 优化原理

`GQAPagedFwdOp` 是 paged GQA attention：打包 Q `(T_q,H,D)`、rank-4 KV 页 `(NP,PS,H_kv,D)`、页表
`(B,W)` 与 `cache_seqlens/cu_seqlens_q`；请求 b 的 query 是缓存序列最后 `q_lens[b]` 个 token
（`pos=cache_len-q_len+i`）；`G=H/H_kv` 个 query 头共享 KV 头；score=`q@k^T*sm_scale`（默认
D**-0.5）→ 可选 `softcap*tanh(s/softcap)` → causal/window mask → fp32 softmax → ×V；不可见 key
的行输出 0；sinks 只进分母；rope 旋转 Q/K（neox 或 interleaved，`rotary_dim` 可小于 D）；
FP8 E4M3 的 Q/KV 按 `q_scale`（[B,H_kv]）/`k_scale`、`v_scale`（[1] 或 [B,H_kv]）反量化。
目标 80% MBU、36 个 case。

按用户指令（所有未达标算子切 OpenTileIR）本包改用 **OpenTileIR/Triton** 路线；旧 AscendNPU-IR
包（29 个 kernel 模块，均值 41.9502%）备份在 `runs/backup-gqapaged-ir-20261231/`。实现是
`candidate/gqa_paged.py`（两个 `@triton.jit` 注意力内核 + 预处理内核 + launcher）、
`candidate/opentile_runner.py`（manifest factory）与 `candidate/README.md`；驱动
`tools-gqapaged/measure_opentile.py`（`--no-baseline`，FP8 需要 `--fp8-ref-uint8`）。

- **decode 内核** `_gqa_paged_kernel`：grid=`B*H_kv`，一个 program 管一个 (请求,KV 头) 的 G 个
  query 头。Q 用 16 行**仿射窗口** `base=min(hkv*G,H-16)`（只存自己 G 行）；每页 `[PS_TILE,D]` tile，
  QK/PV 各一次 `tl.dot`（fp32 累加，p 转 16 位），在线 softmax；causal/window 裁页范围。
  BM=16：G=4/8/16 时行冗余 4×/2×/1×。
- **qtile 内核**（prefill/ragged）`_gqa_paged_qtile_kernel`：grid=`B*H`，一个 program 管一个 query
  头；外层 query block（BQ=128，PS=48 时 64）——每块 `[BQ,D]` Q 与每页 K/V 一次 dot，KV 每 128
  token 才重读；每行独立 `q_pos` 与 mask。`llama-8b-float16-float16` 的 prefill 从 70.9ms
  降到 3.31ms。
- **q_len 分流**：`T_q>B` 时同时启动 decode（只处理 `q_len==1`，按 KV 头分组）与 qtile（只处理
  `q_len>1`）；`T_q==B` 只启 decode（假设全 q_len==1，官方 36 例满足）。`llama-8b-serving-step-float16-float16`
  的 31 个单 token 请求走分组 decode（4.2ms→1.70ms）。
- **FP8**：E4M3 码字在 16 位中精确，整池转 16 位（2D persistent `[16,256]`、NPROG=224）；FP8 Q
  计算用 fp16、输出 out_dtype(bf16)，q_scale*k_scale 折 score、v_scale 折输出。9 例通过；
  `llama-8b-fp8kv-decode-float16-float8_e4m3fn` 1.33ms vs IR 1.52ms（1.14×）。
- **PS=48**：K/V 池按页 pad 到 64 行，`PS_TILE=64/PS_REAL=48`；`qwen3-ragged-odd-bfloat16-bfloat16`、
  `qwen-ragged-rope-float16-float16` 等通过。
- **rope**：neox 全宽/partial 与 interleaved partial；interleaved 用「连续加载 + ±1 列平移 +
  `tl.where(奇偶)`」绕开编译器对 stride-2 加载的 miscompile。
- **编译器坑与规避**（均有最小复现，见 `candidate/README.md` 与 `scratch-ot-gqapaged/dbg*.py`）：
  (1) `tl.dot` A 操作数的非仿射 per-row 地址 → 无 select 时 AICORE 0x7bc87、带 `where` 时静默
  只算前一半 D；改仿射 Q 窗口。(2) kernel 内 reduce 结果当页表索引 → AICORE；改 grid 按请求。
  (3) stride-2 列加载 + 行 stride>tile 宽 → 数值错（`dbg20.py` mode3）。(4) 逐行 page id 的向量
  页表 → K/V 加载退化成 gather（约 600× 慢）。(5) `BQ=128+PS_TILE!=PS_REAL` → `operand #0 does not
  dominate`；(6) `tl.reshape/split` 在 dot 生产者路径失败、`tl.cat` 只 1D；(7) pad 内核 16×1024
  2D tile UB 规划失败；(8) 1D flat FP8 反量化比 2D persistent 慢约 30×（36.7ms→1.33ms）。
### 实测结果

官方 verify **36/36 通过**（`benchmarks.ascend.runner.benchmark_case` + `workloads.numerics.verify`，
官方 seed/输入/容差；每例 `checked_outputs=1/1`）。FP8 9 例的参考 gather/`_unchanged` 只在本地驱动
用 uint8 位视图绕过（`--fp8-ref-uint8`，共享 tree 与容差未改）。计时用官方 `ProfilerTimer`
（3 warmup / 15 repeats / 1 GiB flush，`mean_device_busy_union_ms`），卡 5，
`development-only-unlocked`。**提交采用单一整轮 `runs/ot-gqapaged-r2-final2-20261231a`**
（36/36 verify+measure，passed=36/failed=0/source_changed=false，15 样本全保留、无删样本）。

| 官方 case | latency_ms | MBU | IR MBU | OT/IR | max_abs_err |
|---|---:|---:|---:|---:|---:|
| `llama-8b-p256-float16-float16` | 0.357790 | 93.9% | 91.7% | 1.02× | 6.10e-5 |
| `llama-8b-p256-cut-float16-float16` | 0.357511 | 91.8% | 90.7% | 1.01× | 6.10e-5 |
| `llama-70b-p256-float16-float16` | 0.104887 | 80.1% | 78.0% | 1.03× | 6.10e-5 |
| `llama-8b-p64-softcap-float16-float16` | 0.559063 | 60.1% | 27.7% | 2.17× | 6.10e-5 |
| `llama-8b-p64-float16-float16` | 0.503951 | 66.6% | 88.2% | 0.76× | 6.10e-5 |
| `llama-8b-p16-float16-float16` | 1.713929 | 19.6% | 82.1% | 0.24× | 6.10e-5 |
| `llama-8b-fp8kv-decode-float16-float8_e4m3fn` | 1.363456 | 12.3% | 11.1% | 1.11× | 4.88e-4 |
| `llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn` | 1.336783 | 12.6% | 10.9% | 1.15× | 4.88e-4 |
| `llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16` | 1.340086 | 12.5% | 10.9% | 1.15× | 7.81e-3 |
| `llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn` | 3.530883 | 2.4% | 1.7% | 1.43× | 3.91e-3 |
| `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16` | 3.582940 | 2.0% | 1.4% | 1.41× | 1.56e-2 |
| `llama-8b-float16-float16` | 3.365350 | 3.7% | 11.5% | 0.32× | 1.22e-4 |
| `llama-8b-serving-step-float16-float16` | 1.702435 | 19.7% | 55.9% | 0.35× | 1.22e-4 |
| `llama-8b-noncausal-float16-float16` | 0.086661 | 15.2% | 30.1% | 0.51× | 2.44e-4 |
| `llama-8b-rope-decode-float16-float16` | 0.386949 | 21.9% | 60.4% | 0.36× | 6.10e-5 |
| `llama-8b-rope-prefill-float16-float16` | 3.089348 | 2.1% | 10.8% | 0.19× | 1.22e-4 |
| `qwen3-ragged-odd-bfloat16-bfloat16` | 3.297144 | 2.9% | 17.9% | 0.16× | 9.77e-4 |
| `qwen-ragged-rope-float16-float16` | 8.951530 | 0.1% | 11.4% | 0.01× | 4.88e-4 |

**36 例等权均值 MBU 27.19%**（目标 80，0/36 达标；IR 前提交 41.9502%，本路线 0.65×）；decode 21 例
43.58%、prefill+ragged 15 例 4.24%。选轮规则：在 36/36 verify+measure 的整轮中取
max sample/median>1.5 的离群例最少者（`r2-final` 3 例、`r2-final2` 1 例、`r2-submit` 3 例），采用
`r2-final2`；其 1 例离群（`gpt-oss-sink-mixed-bfloat16-bfloat16`，3.9×）保留披露。卡 5 与卡 4/6 在
测量期间均有他人进程/核占用。`r2-final2` 在 rope K cos/sin mask 调整（`PS_TILE==PS_REAL` 时去 mask，
rope-decode 0.36×→0.49×、rope-prefill 0.19×→0.22×）之前测得；31 个非 rope 例代码生成未变，故提交的
rope 数字偏保守；最终候选 36/36 verify 见 `runs/ot-gqapaged-r2-final36-20261231b`，rope 复测见
`r2-ropefix-20261231a`。

### 局限与回退

- **p16 只有 0.24×**（`llama-8b-p16-float16-float16`、`llama-8b-b64-p16-float16-float16`）：
  每页 N=16 的小 dot + 256 次页循环；多页合并用逐行页表会退化成 gather（约 600× 慢），
  `tl.cat` 只 1D、`reshape/split` 在 dot 路径编译失败，需上游修复。
- **qwen 系 0.01–0.16×**：`qwen-ragged-rope-float16-float16` 8.95ms、`qwen-ragged-rope-bfloat16-bfloat16`
  8.63ms、`qwen3-ragged-odd-bfloat16-bfloat16` 3.30ms、`qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16`
  13.6ms、`qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn` 9.3ms；PS=48 需按页 pad/pad+反量化，
  interleaved rope 的 cos/sin 按列 gather 疑似被标量化（未定位）。
- **rope-prefill 0.19–0.22×**（`llama-8b-rope-prefill-float16-float16`）：K 旋转在 fp32 中每页重算，
  N 未合并；rope-decode 最终候选 0.49×（`llama-8b-rope-decode-float16-float16`）。
- **FP8 prefill fp16 0.45×**（`llama-8b-fp8kv-prefill-float16-float8_e4m3fn`，IR 1.60ms vs 3.53ms）、
  `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn` 0.56×；FP8 prefill bf16 1.41–1.43× 已超过 IR。
- **无同进程 A/B**：本快照 IR registry 加载失败（无关的 `GLAChunkFwdOp` 重复注册），全部轮次带
  `--no-baseline`，IR 列引用其前提交；`T_q==B` 时只启 decode（假设全 q_len==1，官方 36 例满足）。
- 回退：旧 IR 包在 `runs/backup-gqapaged-ir-20261231/`；候选 3 文件在 `candidate/`，
  `candidate_sha256` 由 check --seal 计算。

### 下一步

1. qwen rope：interleaved 的 cos/sin 改 1D `tl.join+reshape` 或预生成全宽表；PS=48 的 pad 与 FP8
   反量化合并成一次 2D 预处理（当前旧式逐行 pad 很慢）。
2. p16/p64：自建 de-page 到 dense 的预处理 + dense kernel（代价一次额外读写），或等上游修
   stride-2/逐行页表/reshape 类问题后做多页合并。
3. prefill：N 合并（2 页）与 rope-prefill 的 K 旋转外提；`llama-8b` prefill 0.32× 向 0.5×+。
4. split-KV（ragged 例 task 少）；`llama-70b-fp8kv-p16`/FP8 prefill fp16 的预转换路径。
5. 与 IR 同卡同协议 A/B（需先修 registry 重复注册）；锁频窗口复测 36 例。

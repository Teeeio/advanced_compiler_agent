# GQAVarlenFwdOp

[项目进度](../README.md) · [提交材料 b3cf8dcb](https://github.com/Teeeio/advanced_compiler_agent/tree/b3cf8dcb1499c14e83fefbd82cc686e199076774/operators/GQAVarlenFwdOp/submission) · 2026-12-31

[![GQAVarlenFwdOp · MBU 与用例覆盖](../versions/GQAVarlenFwdOp/b3cf8dcb1499c14e83fefbd82cc686e199076774.svg)](../versions/GQAVarlenFwdOp/b3cf8dcb1499c14e83fefbd82cc686e199076774.svg)

**自动摘录**　本轮　OpenTileIR 路线（candidate 3 文件：gqa_varlen.py 3 个 Triton 内核… · 下一步　1) interleaved RoPE 预旋转 4 例 0.33–0.35%（42×/26×）：移位读被…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · OpenTileIR

**本轮验证**　共 39 例，正确性通过 39 例。

**平均 MBU 9.386%**，距 80% 目标还差 70.614 个百分点。

已测 39 例中，0 例的 MBU 达到 80%。最低的两例依次为 `qwen-ragged-rope-bfloat16`（0.334%）、`qwen-ragged-rope-float16`（0.334%）。

**下一步**　1) interleaved RoPE 预旋转 4 例 0.33–0.35%（42×/26×）：移位读被 scalarize，需 affine 指针偏移/edge guard 或编译器支持 stride-2 load→dot；2) fp8 1.4–2.5×：3 个 dequant 预 pass，可融合或用原生 fp8 载入；3) rope neox 1.96–2.79×、partial 3 个 dot；4) q-lt-kv/long-w1024 1.4–1.7×：tile/grid 与按 offset 自适应 BM/BN；5) 距 80% 目标远，先追平 IR 再谈结构优化。

**提交说明**　OpenTileIR 路线（candidate 3 文件：gqa_varlen.py 3 个 Triton 内核 + opentile_runner.py + README；Triton-Ascend 3.6.0 + OpenTileAS）：varlen GQA attention（BM=BN=128，gemma D=512 用 32/64），interleaved RoPE 预旋转、fp8 dequant 预 pass。官方 39/39 verify（o 1/1），max_abs_err fp16 0.000244–0.001953 / bf16 0.001953–0.015625 / fp8 0.00390625。3/15/1GiB、卡 4、未锁频、load ~130、卡 4 有外部占用，采用单一整轮 v13：39 例等权均值 MBU 9.386%（IR 12.7744%，~0.73×；13/39 例更快；gemma 0.71×、sink 0.86×、interleaved 34× 拖分）。

[本路线历史最佳 9.386%](https://github.com/Teeeio/advanced_compiler_agent/commit/b3cf8dcb1499c14e83fefbd82cc686e199076774)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 24/24 · MBU 7.404%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gemma4-26b-a4b-ragged-bfloat16` | cu_seqlens_kv 4 int32 · cu_seqlens_q 4 int32 · is_causal=True · k 6048×2×512 bfloat16 · o 6048×16×512 bfloat16 · pos_encoding_mode=none · q 6048×16×512 bfloat16 · rope_layout=neox · v 6048×2×512 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 2575.029 | 5.411% | -74.589 |
| `gemma4-26b-a4b-ragged-float16` | cu_seqlens_kv 4 int32 · cu_seqlens_q 4 int32 · is_causal=True · k 6048×2×512 float16 · o 6048×16×512 float16 · pos_encoding_mode=none · q 6048×16×512 float16 · rope_layout=neox · v 6048×2×512 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 2574.993 | 5.412% | -74.588 |
| `gemma4-31b-q-lt-kv-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×4×512 bfloat16 · o 1024×32×512 bfloat16 · pos_encoding_mode=none · q 1024×32×512 bfloat16 · rope_layout=neox · v 3072×4×512 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 997.033 | 5.784% | -74.216 |
| `gemma4-31b-q-lt-kv-float16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×4×512 float16 · o 1024×32×512 float16 · pos_encoding_mode=none · q 1024×32×512 float16 · rope_layout=neox · v 3072×4×512 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.0004883 | opentile | 995.717 | 5.792% | -74.208 |
| `gemma4-31b-uniform-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 4096×4×512 bfloat16 · o 4096×32×512 bfloat16 · pos_encoding_mode=none · q 4096×32×512 bfloat16 · rope_layout=neox · v 4096×4×512 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 3123.139 | 6.043% | -73.957 |
| `gemma4-31b-uniform-float16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 4096×4×512 float16 · o 4096×32×512 float16 · pos_encoding_mode=none · q 4096×32×512 float16 · rope_layout=neox · v 4096×4×512 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 3123.093 | 6.043% | -73.957 |
| `gpt-oss-q-lt-kv-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×64 bfloat16 · o 1024×64×64 bfloat16 · pos_encoding_mode=none · q 1024×64×64 bfloat16 · rope_layout=neox · v 3072×8×64 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 359.777 | 4.007% | -75.993 |
| `gpt-oss-q-lt-kv-float16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×64 float16 · o 1024×64×64 float16 · pos_encoding_mode=none · q 1024×64×64 float16 · rope_layout=neox · v 3072×8×64 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.0004883 | opentile | 359.463 | 4.011% | -75.989 |
| `gpt-oss-rope-interleaved-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×64 bfloat16 · o 2048×64×64 bfloat16 · pos_encoding_mode=rope · q 2048×64×64 bfloat16 · rope_cos 512×32 bfloat16 · rope_layout=interleaved · rope_sin 512×32 bfloat16 · v 2048×8×64 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 6672.216 | 0.354% | -79.646 |
| `gpt-oss-rope-interleaved-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×64 float16 · o 2048×64×64 float16 · pos_encoding_mode=rope · q 2048×64×64 float16 · rope_cos 512×32 float16 · rope_layout=interleaved · rope_sin 512×32 float16 · v 2048×8×64 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 6670.922 | 0.354% | -79.646 |
| `gpt-oss-sink-mixed-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2066×8×64 bfloat16 · o 1042×64×64 bfloat16 · pos_encoding_mode=none · q 1042×64×64 bfloat16 · rope_layout=neox · sinks 64 float32 · v 2066×8×64 bfloat16 · validate_inputs=False · window_size_left=128 · window_size_right=-1 | 0.007812 | opentile | 96.128 | 13.851% | -66.149 |
| `gpt-oss-sink-mixed-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2066×8×64 float16 · o 1042×64×64 float16 · pos_encoding_mode=none · q 1042×64×64 float16 · rope_layout=neox · sinks 64 float32 · v 2066×8×64 float16 · validate_inputs=False · window_size_left=128 · window_size_right=-1 | 0.0009766 | opentile | 96.105 | 13.854% | -66.146 |
| `gpt-oss-uniform-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×64 bfloat16 · o 2048×64×64 bfloat16 · pos_encoding_mode=none · q 2048×64×64 bfloat16 · rope_layout=neox · v 2048×8×64 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 189.227 | 12.468% | -67.532 |
| `gpt-oss-uniform-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×64 float16 · o 2048×64×64 float16 · pos_encoding_mode=none · q 2048×64×64 float16 · rope_layout=neox · v 2048×8×64 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 189.542 | 12.447% | -67.553 |
| `llama-70b-fp8-q-lt-kv-float8_e4m3fn-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×128 float8_e4m3fn · k_scale 2×8 float32 · o 1024×64×128 bfloat16 · out_dtype=bfloat16 · pos_encoding_mode=none · q 1024×64×128 float8_e4m3fn · q_scale 2×8 float32 · rope_layout=neox · v 3072×8×128 float8_e4m3fn · v_scale 2×8 float32 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 558.646 | 3.519% | -76.481 |
| `llama-70b-long-w1024-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 8192×8×128 bfloat16 · o 8192×64×128 bfloat16 · pos_encoding_mode=none · q 8192×64×128 bfloat16 · rope_layout=neox · v 8192×8×128 bfloat16 · validate_inputs=False · window_size_left=1024 · window_size_right=-1 | 0.01562 | opentile | 2245.541 | 8.405% | -71.595 |
| `llama-70b-long-w1024-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 8192×8×128 float16 · o 8192×64×128 float16 · pos_encoding_mode=none · q 8192×64×128 float16 · rope_layout=neox · v 8192×8×128 float16 · validate_inputs=False · window_size_left=1024 · window_size_right=-1 | 0.001953 | opentile | 2245.247 | 8.406% | -71.594 |
| `llama-70b-q-lt-kv-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×128 bfloat16 · o 1024×64×128 bfloat16 · pos_encoding_mode=none · q 1024×64×128 bfloat16 · rope_layout=neox · v 3072×8×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 430.767 | 6.694% | -73.306 |
| `llama-70b-q-lt-kv-float16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×128 float16 · o 1024×64×128 float16 · pos_encoding_mode=none · q 1024×64×128 float16 · rope_layout=neox · v 3072×8×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.0002441 | opentile | 430.713 | 6.695% | -73.305 |
| `llama-70b-short-w256-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 bfloat16 · o 2048×64×128 bfloat16 · pos_encoding_mode=none · q 2048×64×128 bfloat16 · rope_layout=neox · v 2048×8×128 bfloat16 · validate_inputs=False · window_size_left=256 · window_size_right=-1 | 0.01562 | opentile | 215.701 | 21.876% | -58.124 |
| `llama-70b-short-w256-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float16 · o 2048×64×128 float16 · pos_encoding_mode=none · q 2048×64×128 float16 · rope_layout=neox · v 2048×8×128 float16 · validate_inputs=False · window_size_left=256 · window_size_right=-1 | 0.001953 | opentile | 215.414 | 21.905% | -58.095 |
| `qwen-ragged-rope-bfloat16` | cu_seqlens_kv 4 int32 · cu_seqlens_q 4 int32 · is_causal=True · k 4017×2×128 bfloat16 · o 3018×16×128 bfloat16 · pos_encoding_mode=rope · q 3018×16×128 bfloat16 · rope_cos 3000×64 bfloat16 · rope_layout=interleaved · rope_sin 3000×64 bfloat16 · v 4017×2×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 5545.983 | 0.334% | -79.666 |
| `qwen-ragged-rope-float16` | cu_seqlens_kv 4 int32 · cu_seqlens_q 4 int32 · is_causal=True · k 4017×2×128 float16 · o 3018×16×128 float16 · pos_encoding_mode=rope · q 3018×16×128 float16 · rope_cos 3000×64 float16 · rope_layout=interleaved · rope_sin 3000×64 float16 · v 4017×2×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.0009766 | opentile | 5545.103 | 0.334% | -79.666 |
| `qwen3-fp8-ragged-float8_e4m3fn-bfloat16` | cu_seqlens_kv 6 int32 · cu_seqlens_q 6 int32 · is_causal=True · k 6146×4×128 float8_e4m3fn · k_scale 5×4 float32 · o 3017×32×128 bfloat16 · out_dtype=bfloat16 · pos_encoding_mode=none · q 3017×32×128 float8_e4m3fn · q_scale 5×4 float32 · rope_layout=neox · v 6146×4×128 float8_e4m3fn · v_scale 5×4 float32 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 731.781 | 3.704% | -76.296 |

### Llama 8B · 性能已测 15/15 · MBU 12.557%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-fp8-float8_e4m3fn-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float8_e4m3fn · k_scale 4×8 float32 · o 2048×32×128 bfloat16 · out_dtype=bfloat16 · pos_encoding_mode=none · q 2048×32×128 float8_e4m3fn · q_scale 4×8 float32 · rope_layout=neox · v 2048×8×128 float8_e4m3fn · v_scale 4×8 float32 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 179.509 | 10.223% | -69.777 |
| `llama-8b-fp8-sink-float8_e4m3fn-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float8_e4m3fn · k_scale 4×8 float32 · o 2048×32×128 bfloat16 · out_dtype=bfloat16 · pos_encoding_mode=none · q 2048×32×128 float8_e4m3fn · q_scale 4×8 float32 · rope_layout=neox · sinks 32 float32 · v 2048×8×128 float8_e4m3fn · v_scale 4×8 float32 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.003906 | opentile | 178.888 | 10.258% | -69.742 |
| `llama-8b-fp8-w256-float8_e4m3fn-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float8_e4m3fn · k_scale 4×8 float32 · o 2048×32×128 bfloat16 · out_dtype=bfloat16 · pos_encoding_mode=none · q 2048×32×128 float8_e4m3fn · q_scale 4×8 float32 · rope_layout=neox · v 2048×8×128 float8_e4m3fn · v_scale 4×8 float32 · validate_inputs=False · window_size_left=256 · window_size_right=-1 | 0.003906 | opentile | 174.037 | 10.544% | -69.456 |
| `llama-8b-long-w1024-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 8192×8×128 bfloat16 · o 8192×32×128 bfloat16 · pos_encoding_mode=none · q 8192×32×128 bfloat16 · rope_layout=neox · v 8192×8×128 bfloat16 · validate_inputs=False · window_size_left=1024 · window_size_right=-1 | 0.01562 | opentile | 1129.238 | 9.286% | -70.714 |
| `llama-8b-long-w1024-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 8192×8×128 float16 · o 8192×32×128 float16 · pos_encoding_mode=none · q 8192×32×128 float16 · rope_layout=neox · v 8192×8×128 float16 · validate_inputs=False · window_size_left=1024 · window_size_right=-1 | 0.001953 | opentile | 1128.848 | 9.289% | -70.711 |
| `llama-8b-q-lt-kv-bfloat16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×128 bfloat16 · o 1024×32×128 bfloat16 · pos_encoding_mode=none · q 1024×32×128 bfloat16 · rope_layout=neox · v 3072×8×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 225.373 | 8.142% | -71.858 |
| `llama-8b-q-lt-kv-float16` | cu_seqlens_kv 3 int32 · cu_seqlens_q 3 int32 · is_causal=True · k 3072×8×128 float16 · o 1024×32×128 float16 · pos_encoding_mode=none · q 1024×32×128 float16 · rope_layout=neox · v 3072×8×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.0002441 | opentile | 225.260 | 8.146% | -71.854 |
| `llama-8b-rope-partial-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2041×8×128 bfloat16 · o 1018×32×128 bfloat16 · pos_encoding_mode=rope · q 1018×32×128 bfloat16 · rope_cos 1024×32 bfloat16 · rope_layout=neox · rope_sin 1024×32 bfloat16 · rotary_dim=64 · v 2041×8×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 255.162 | 6.165% | -73.835 |
| `llama-8b-rope-partial-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2041×8×128 float16 · o 1018×32×128 float16 · pos_encoding_mode=rope · q 1018×32×128 float16 · rope_cos 1024×32 float16 · rope_layout=neox · rope_sin 1024×32 float16 · rotary_dim=64 · v 2041×8×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 255.538 | 6.156% | -73.844 |
| `llama-8b-short-w256-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 bfloat16 · o 2048×32×128 bfloat16 · pos_encoding_mode=none · q 2048×32×128 bfloat16 · rope_layout=neox · v 2048×8×128 bfloat16 · validate_inputs=False · window_size_left=256 · window_size_right=-1 | 0.01562 | opentile | 111.961 | 23.414% | -56.586 |
| `llama-8b-short-w256-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float16 · o 2048×32×128 float16 · pos_encoding_mode=none · q 2048×32×128 float16 · rope_layout=neox · v 2048×8×128 float16 · validate_inputs=False · window_size_left=256 · window_size_right=-1 | 0.001953 | opentile | 122.938 | 21.323% | -58.677 |
| `llama-8b-uniform-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 bfloat16 · o 2048×32×128 bfloat16 · pos_encoding_mode=none · q 2048×32×128 bfloat16 · rope_layout=neox · v 2048×8×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 117.077 | 22.391% | -57.609 |
| `llama-8b-uniform-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float16 · o 2048×32×128 float16 · pos_encoding_mode=none · q 2048×32×128 float16 · rope_layout=neox · v 2048×8×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 117.539 | 22.303% | -57.697 |
| `llama-8b-uniform-rope-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 bfloat16 · o 2048×32×128 bfloat16 · pos_encoding_mode=rope · q 2048×32×128 bfloat16 · rope_cos 512×64 bfloat16 · rope_layout=neox · rope_sin 512×64 bfloat16 · v 2048×8×128 bfloat16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 253.873 | 10.358% | -69.642 |
| `llama-8b-uniform-rope-float16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · is_causal=True · k 2048×8×128 float16 · o 2048×32×128 float16 · pos_encoding_mode=rope · q 2048×32×128 float16 · rope_cos 512×64 float16 · rope_layout=neox · rope_sin 512×64 float16 · v 2048×8×128 float16 · validate_inputs=False · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 254.027 | 10.352% | -69.648 |

## 提交者的分析与经验

### GQAVarlenFwdOp · OpenTileIR 经验（fanfangfei，2026-12-30，卡 4）

> **路线切换**：按用户指令「所有未达标算子都切 OpenTileIR」，本提交包从 AscendNPU-IR r6
> （39/39，均值 MBU 12.7744%，`candidate_sha256 c887f1d4…`）切到 OpenTileIR。旧包备份
> `runs/backup-gqavarlen-ir-20261230/`（r6 的 15 文件 candidate + results / environment /
> submission / experience + 逐文件 sha + README）；试点目录 `candidate_ot/` 归档
> `runs/ot-gqavarlen-candidate_ot-20261230/`；`submission/candidate/` = OT 候选 3 文件
> （`gqa_varlen.py`、`opentile_runner.py`、`README.md`）。采用**单一整轮**
> `runs/gqa-varlen-ot-v13-full39`（39/39 measured，未逐例拼接、15 样本全保留），卡 4、
> `development-only-unlocked`、3/15/1GiB、`--no-baseline`；`source_changed=false`。
> **未 push、未改共享 tree**（`workloads/`、`benchmarks/`、OpenTileAS/OpenTileConverter 均未动）。

### 优化原理

- 语义（`workloads/attention/gqa/varlen.py`）：packed THD q/k/v + `cu_seqlens_q/kv`；请求 b 的
  q token i 位于 `kv_len - q_len + i`（bottom-right 对齐），k token j 在 j；causal 为
  `kv_pos <= q_pos`；无可见 key 的行输出 0；`sinks` 每 head 一个未缩放 logit 只进分母
  （`-inf` 禁用、`+inf` 行输出 0）；RoPE neox/interleaved（通道 >R 直通，fp32 旋转后 cast 回输入
  dtype）；FP8 按 (b,hkv) scale 在 fp32 反量化后 cast `out_dtype`(bf16) 再算。
- 3 个 Triton 内核（`candidate/gqa_varlen.py`）：
  1. `_gqa_varlen_kernel`：grid `(B*H, ceil(max q_len/BM))`，每 program 一个
     (request, query head, query block)、`hkv = h // G`；Q/K/V 用仿射 2-D tile（行 stride
     `H*D` / `H_kv*D`）；kv 块按 causal/window 裁剪；fp32 online softmax；`BM=BN=128`。
     gemma4 D=512 的 6 例（`gemma4-31b-uniform-*`、`gemma4-31b-q-lt-kv-*`、
     `gemma4-26b-a4b-ragged-*`）由 runner 选 `BM=32, BN=64`（128×512 fp32 acc 放不进 UB）。
  2. `_rope_interleaved_kernel`：interleaved RoPE 的预旋转（连续读 `x[j]`、`x[j+1]`、`x[j-1]`
     加奇偶掩码，fp32 旋转后写回同 interleaved 通道序），再以 no-RoPE 路径进 attention。
  3. `_dequant_fp8_kernel` + `_e4m3_to_f32`：uint8 位视图 → 软件 e4m3→f32 → 乘 per-(b,hkv)
     scale → cast bf16；q 用 `h//G` 的 scale，k/v 用 hkv。
- neox RoPE 在 attention 核内融合为两个半宽 `tl.dot`（partial R 的
  `llama-8b-rope-partial-*` 再加一个直通 dot），不做通道 concat。
- 工具链发现（均有最小复现/证据）：
  a) `tl.reshape`+`tl.split` 被折进 load 成 strided memref → opentileas
     `CCE lowering requires a static contiguous memref base`。
  b) **stride-2 load 喂 `tl.dot` 在完整 attention kernel 里 miscompile**：v1 核内 interleaved
     RoPE 时 Q tile 行 ≥ BM/2 读成 0（`V=identity` 反读出概率矩阵），同样形状/掩码/循环的孤立
     probe 正确；4 个 interleaved 例（`gpt-oss-rope-interleaved-*`、`qwen-ragged-rope-*`）
     改用独立预旋转后 verify 通过（与 Mamba2 试点的 strided-tile 发现同族）。
  c) UB 上限：dequant `BM=128,D=128` 展开 9 个 fp32/int32 临时量 528KiB > 253952B
     （`[PlanMemory] UB planning failed`，npu 侧 `rtStreamSynchronize 0x7bc9b`；坏 launch 会
     污染后续用例）；改 BM=32。gemma 的 128×512 fp32 acc 同样溢出。
  d) masked/非仿射 load 被 scalarize：预旋转最初 40–50 ms，改 grid=T 无 mask + clamp 后 6.7 ms
     （同规模无移位 elementwise kernel 34 µs）；masked 3-D tile 更慢。
  e) FP8 无原生 cast 进 dot（沿用 MLAPaged 的 uint8 + 软件 e4m3 写法）；官方 verify 的
     `_unchanged` 在 `aclnnIsClose` 上不支持 float8 → 仅 driver 里加 uint8 位视图分支
     （参考与容差未改）。

### 实测结果

- 采用轮 `runs/gqa-varlen-ot-v13-full39`：**39/39 verify + measured**，等权均值
  **MBU 9.3860%**（IR r6 12.7744%，约 **0.73×**），**13/39 例快于 IR**。
- `max_abs_err`：fp16 0.000244–0.001953、bf16 0.001953–0.015625、fp8 0.00390625；与 IR 同值或更优。
- 分桶（OT 均值 MBU / IR 均值 MBU / OT÷IR 延迟中位）：uniform 17.40 / 17.52 / 1.05；
  window 15.49 / 17.90 / 1.26；q-lt-kv 6.28 / 10.32 / 1.73；sink+window 13.85 / 11.84 / 0.86；
  gemma D=512 5.75 / 4.00 / **0.71**；rope neox 8.26 / 18.71 / 2.36；fp8 7.65 / 10.64 / 1.40；
  rope interleaved 0.34 / 11.81 / **34.1**。
- 代表例（latency µs / MBU）：`llama-8b-uniform-bfloat16` 117.1 / 22.39%（IR 128.7 / 20.37）；
  `llama-8b-short-w256-bfloat16` 112.0 / 23.41%（最快）；`gpt-oss-sink-mixed-bfloat16`
  96.1 / 13.85%；`gemma4-31b-uniform-bfloat16` 3123.1 / 6.04%（IR 4409.7 / 4.28）；
  `llama-8b-fp8-float8_e4m3fn-bfloat16` 179.5 / 10.22%；
  `gpt-oss-rope-interleaved-bfloat16` 6672.2 / 0.35%；`qwen-ragged-rope-float16`
  5545.1 / 0.33%（最低）。全表见 `candidate/README.md` §4。
- 噪声/离群：`llama-8b-short-w256-float16` 有 1 个 >2× 中位样本（2.09×，stdev/median 28.1%），
  保留未删；其余 38 例 stdev/median <3%。主机 load ~130、卡 4 有外部占用。
- 协议：官方 `benchmarks.ascend.runner.benchmark_case` verify + `ProfilerTimer`
  （WARMUP=3、REPEATS=15、1GiB flush、mean device busy union）；`development-only-unlocked`
  （site guard 只服务设备 0、无 clock lock，driver-only 旁路）；只用卡 4（0/1/2/3/5/6 未碰）。

### 局限与回退

- interleaved RoPE 预旋转 6.7 ms / 5.5 ms（42×/26×）：4 例（`gpt-oss-rope-interleaved-*`、
  `qwen-ragged-rope-*`）拉低全量均值——去掉这 4 例后 35 例均值 10.42%。根因是移位读被
  scalarize（以及编译器不支持 stride-2 load 进 dot）。
- neox rope 1.96–2.79×（`llama-8b-uniform-rope-*`、`llama-8b-rope-partial-*`，partial 3 个
  dot）；fp8 1.36–2.51×（5 例，3 个 dequant 预 pass）；q-lt-kv 1.5–1.7×；long-w1024 1.4–1.7×。
- 未锁频、guard 旁路、load ~130；不可与锁频/独占窗口的数据直接比。
- **回退**：把 `runs/backup-gqavarlen-ir-20261230/{candidate,results.jsonl,environment.json,
  submission.json,experience.md}` 拷回 `operators/GQAVarlenFwdOp/submission/` 即恢复 r6
  AscendNPU-IR 包（旧 `candidate_sha256 c887f1d4…`、`results_sha256 6d3b4b97…`、均值 12.7744%）；
  OT 候选另存 `runs/ot-gqavarlen-candidate_ot-20261230/`。
- 当前 `stage=optimization`（39/39 但均值 9.386% < 80% 目标），不是 S4。
- driver 的 raw `mbu_pct/mfu_pct` 因 catalog 路径缺失为 0；提交 `results.jsonl` 由
  `tools-gqavarlen/assemble_openTile.py` 用 fork `scripts/stages/cases.json` 的
  `declared_bytes/flops` 按 check.py 口径重算（已用 IR 的 `mbu_pct` 逐例核对同口径）。

### 下一步

1. **interleaved 预旋转**：affine 指针偏移 + edge guard/padding，或推动编译器修 stride-2 load→dot
   （修好后核内融合，省掉 Q/K 读写与额外 kernel）；目标把 4 例从 0.34% 提到 ~8%，全量均值
   9.39% → ~10.2%。
2. **fp8**：把 3 个 dequant 预 pass 融合/流水，或支持原生 fp8 载入后并入 attention。
3. **neox rope**：partial 例直通 dot 合并、BM/BN 调参；当前 fused neox 0.254 ms 已比预旋转版
   0.638 ms 快。
4. **q-lt-kv / long-w1024**：按 q/kv offset 调 BM/BN 与 kv 块循环（当前裁剪只用 causal/window）。
5. 目标 80% 仍远（0.73×IR）；下一轮先追平 IR，再谈结构优化（q-lt-kv/window 的 kv 复用与
   多 stage 流水）。

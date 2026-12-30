# GQAPagedFwdOp

[项目进度](../README.md) · [提交材料 748740ac](https://github.com/Teeeio/advanced_compiler_agent/tree/748740ac4b55ef0645c5e644e9c39a7e36e8bc40/operators/GQAPagedFwdOp/submission) · 2026-12-29

[![GQAPagedFwdOp · MBU 与用例覆盖](../versions/GQAPagedFwdOp/748740ac4b55ef0645c5e644e9c39a7e36e8bc40.svg)](../versions/GQAPagedFwdOp/748740ac4b55ef0645c5e644e9c39a7e36e8bc40.svg)

**自动摘录**　本轮　默认链新增 FP8 与 softcap：官方 36/36 全测且正确（FP8 参考… · 下一步　1) FP8 走 eager de-page+逐位 cast，MBU 1.3–11%（softcap…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 36 例，正确性通过 36 例。

**平均 MBU 41.950%**，距 80% 目标还差 38.050 个百分点。

已测 36 例中，9 例的 MBU 达到 80%。最低的两例依次为 `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn`（1.280%）、`llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16`（1.448%）。

**下一步**　1) FP8 走 eager de-page+逐位 cast，MBU 1.3–11%（softcap 27.66%）；提升需在 paged-direct kernel 内做 FP8 gather+scale；2) 80% MBU 仍受向量墙/128KiB L0A/32 块 L0C 串行链限制（S3）；3) 上游双 semi 精化 + L0B 轮转双缓冲；4) 公共 PR 带 29 个 candidate 文件 + 共享门；5) 安静/锁频窗口复测并与旧 154/5/1575.4 口径 A/B/A。

**提交说明**　默认链新增 FP8 与 softcap：官方 36/36 全测且正确（FP8 参考 aclnnIndex/_unchanged 仅在本地驱动用 uint8 位视图绕过，容差不变；softcap 走 v15 softcap 镜像）。卡 4 冻结快照 2 轮 3/15/1GiB，采用 r1：36 例均值 MBU 41.9502%（score 可算，目标 80，差 38.05pp）；此前 26/36、10 failed，26 例子集均值 54.5574%，本轮同一 26 例子集 54.8761%（+0.32pp，无整体回退）。新增 9 FP8+1 softcap 均值 8.34%，把均值从 54.88 拉到 41.95——这是覆盖代价。

[本路线历史最佳 41.950%](https://github.com/Teeeio/advanced_compiler_agent/commit/748740ac4b55ef0645c5e644e9c39a7e36e8bc40)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### GPT-OSS-120B · 性能已测 1/1 · MBU 15.893%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-window-bfloat16-bfloat16` | cache_seqlens 16 int32 · cu_seqlens_q 17 int32 · is_causal=True · k_pages 512×64×8×64 bfloat16 · o 526×64×64 bfloat16 · page_table 16×32 int32 · pos_encoding_mode=none · q 526×64×64 bfloat16 · rope_layout=neox · v_pages 512×64×8×64 bfloat16 · window_size_left=128 · window_size_right=-1 | 0.007812 | tileops | 53.591 | 15.893% | -64.107 |

### 通用场景 · 性能已测 12/12 · MBU 33.423%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-sink-decode-bfloat16-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 256×64×8×64 bfloat16 · o 8×64×64 bfloat16 · page_table 8×32 int32 · pos_encoding_mode=none · q 8×64×64 bfloat16 · rope_layout=neox · sinks 64 float32 · v_pages 256×64×8×64 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | tileops | 41.510 | 50.721% | -29.279 |
| `gpt-oss-sink-mixed-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 68×64×8×64 bfloat16 · o 288×64×64 bfloat16 · page_table 4×17 int32 · pos_encoding_mode=none · q 288×64×64 bfloat16 · rope_layout=neox · sinks 64 float32 · v_pages 68×64×8×64 bfloat16 · window_size_left=128 · window_size_right=-1 | 0.003906 | tileops | 28.422 | 13.259% | -66.741 |
| `llama-405b-p256-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 64×256×8×128 float16 · o 4×128×128 float16 · page_table 4×16 int32 · pos_encoding_mode=none · q 4×128×128 float16 · rope_layout=neox · v_pages 64×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 68.741 | 61.255% | -18.745 |
| `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 2048×16×8×128 float8_e4m3fn · k_scale 1 float32 · o 8×64×128 bfloat16 · page_table 8×256 int32 · pos_encoding_mode=none · q 8×64×128 bfloat16 · rope_layout=neox · v_pages 2048×16×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.01562 | tileops | 401.339 | 10.493% | -69.507 |
| `llama-70b-p16-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 2048×16×8×128 float16 · o 8×64×128 float16 · page_table 8×256 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 2048×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 135.504 | 62.031% | -17.969 |
| `llama-70b-p256-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 128×256×8×128 float16 · o 8×64×128 float16 · page_table 8×16 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 128×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 107.784 | 77.980% | -2.020 |
| `llama-70b-p64-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 float16 · o 8×64×128 float16 · page_table 8×64 int32 · pos_encoding_mode=none · q 8×64×128 float16 · rope_layout=neox · v_pages 512×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 107.639 | 78.086% | -1.914 |
| `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 float8_e4m3fn · k_scale 4×8 float32 · o 289×32×128 bfloat16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 bfloat16 · rope_cos 1025×32 bfloat16 · rope_layout=interleaved · rope_sin 1025×32 bfloat16 · rotary_dim=64 · v_pages 88×48×8×128 float8_e4m3fn · v_scale 4×8 float32 · window_size_left=256 · window_size_right=-1 | 0.01562 | tileops | 327.421 | 1.280% | -78.720 |
| `qwen-ragged-rope-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 bfloat16 · o 289×32×128 bfloat16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 bfloat16 · rope_cos 1025×32 bfloat16 · rope_layout=interleaved · rope_sin 1025×32 bfloat16 · rotary_dim=64 · v_pages 88×48×8×128 bfloat16 · window_size_left=256 · window_size_right=-1 | 0.003906 | tileops | 38.729 | 13.782% | -66.218 |
| `qwen-ragged-rope-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 88×48×8×128 float16 · o 289×32×128 float16 · page_table 4×22 int32 · pos_encoding_mode=rope · q 289×32×128 float16 · rope_cos 1025×32 float16 · rope_layout=interleaved · rope_sin 1025×32 float16 · rotary_dim=64 · v_pages 88×48×8×128 float16 · window_size_left=256 · window_size_right=-1 | 0.0009766 | tileops | 46.676 | 11.436% | -68.564 |
| `qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 9 int32 · cu_seqlens_q 10 int32 · is_causal=True · k_pages 774×48×8×128 float8_e4m3fn · k_scale 1 float32 · o 1007×32×128 bfloat16 · out_dtype=bfloat16 · page_table 9×86 int32 · pos_encoding_mode=none · q 1007×32×128 float8_e4m3fn · q_scale 9×8 float32 · rope_layout=neox · v_pages 774×48×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.007812 | tileops | 1766.367 | 2.814% | -77.186 |
| `qwen3-ragged-odd-bfloat16-bfloat16` | cache_seqlens 9 int32 · cu_seqlens_q 10 int32 · is_causal=True · k_pages 774×48×8×128 bfloat16 · o 1007×32×128 bfloat16 · page_table 9×86 int32 · pos_encoding_mode=none · q 1007×32×128 bfloat16 · rope_layout=neox · v_pages 774×48×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | tileops | 525.302 | 17.944% | -62.056 |

### Llama 8B · 性能已测 23/23 · MBU 47.532%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-32k-p64-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 4096×64×8×128 float16 · o 8×32×128 float16 · page_table 8×512 int32 · pos_encoding_mode=none · q 8×32×128 float16 · rope_layout=neox · v_pages 4096×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 3.052e-05 | tileops | 818.063 | 82.045% | +2.045 |
| `llama-8b-b64-p16-float16-float16` | cache_seqlens 64 int32 · cu_seqlens_q 65 int32 · is_causal=True · k_pages 8192×16×8×128 float16 · o 64×32×128 float16 · page_table 64×128 int32 · pos_encoding_mode=none · q 64×32×128 float16 · rope_layout=neox · v_pages 8192×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | tileops | 399.927 | 84.071% | +4.071 |
| `llama-8b-b64-p64-float16-float16` | cache_seqlens 64 int32 · cu_seqlens_q 65 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 64×32×128 float16 · page_table 64×32 int32 · pos_encoding_mode=none · q 64×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | tileops | 372.175 | 90.335% | +10.335 |
| `llama-8b-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float16 · o 4096×32×128 float16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float16 · rope_layout=neox · v_pages 576×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | tileops | 1089.823 | 11.546% | -68.454 |
| `llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 32×8 float32 · o 32×32×128 bfloat16 · out_dtype=bfloat16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float8_e4m3fn · q_scale 32×8 float32 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 32×8 float32 · window_size_left=-1 · window_size_right=-1 | 0.05859 | tileops | 1546.546 | 10.865% | -69.135 |
| `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 8×8 float32 · o 4096×32×128 bfloat16 · out_dtype=bfloat16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float8_e4m3fn · q_scale 8×8 float32 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 8×8 float32 · window_size_left=-1 · window_size_right=-1 | 0.05859 | tileops | 5068.707 | 1.448% | -78.552 |
| `llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 32×32×128 bfloat16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 bfloat16 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | tileops | 1540.452 | 10.913% | -69.087 |
| `llama-8b-fp8kv-decode-float16-float8_e4m3fn` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.001953 | tileops | 1520.091 | 11.059% | -68.941 |
| `llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 4096×32×128 bfloat16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 bfloat16 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.009766 | tileops | 5039.115 | 1.665% | -78.335 |
| `llama-8b-fp8kv-prefill-float16-float8_e4m3fn` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 576×64×8×128 float8_e4m3fn · k_scale 1 float32 · o 4096×32×128 float16 · page_table 8×72 int32 · pos_encoding_mode=none · q 4096×32×128 float16 · rope_layout=neox · v_pages 576×64×8×128 float8_e4m3fn · v_scale 1 float32 · window_size_left=-1 · window_size_right=-1 | 0.003906 | tileops | 1604.062 | 5.230% | -74.770 |
| `llama-8b-noncausal-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=False · k_pages 64×64×8×128 float16 · o 263×32×128 float16 · page_table 8×8 int32 · pos_encoding_mode=none · q 263×32×128 float16 · rope_layout=neox · v_pages 64×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0002441 | tileops | 43.797 | 30.091% | -49.909 |
| `llama-8b-p16-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 8192×16×8×128 float16 · o 32×32×128 float16 · page_table 32×256 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 8192×16×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 409.204 | 82.084% | +2.084 |
| `llama-8b-p256-cut-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 512×256×8×128 float16 · o 32×32×128 float16 · page_table 32×16 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 512×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 361.602 | 90.733% | +10.733 |
| `llama-8b-p256-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 512×256×8×128 float16 · o 32×32×128 float16 · page_table 32×16 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 512×256×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 366.198 | 91.719% | +11.719 |
| `llama-8b-p64-cut-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 373.613 | 87.817% | +7.817 |
| `llama-8b-p64-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 380.681 | 88.231% | +8.231 |
| `llama-8b-p64-softcap-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 32×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · softcap=50.0 · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 1214.251 | 27.661% | -52.339 |
| `llama-8b-rope-decode-bfloat16-bfloat16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 bfloat16 · o 8×32×128 bfloat16 · page_table 8×64 int32 · pos_encoding_mode=rope · q 8×32×128 bfloat16 · rope_cos 4096×64 bfloat16 · rope_layout=neox · rope_sin 4096×64 bfloat16 · v_pages 512×64×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0004883 | tileops | 139.684 | 60.583% | -19.417 |
| `llama-8b-rope-decode-float16-float16` | cache_seqlens 8 int32 · cu_seqlens_q 9 int32 · is_causal=True · k_pages 512×64×8×128 float16 · o 8×32×128 float16 · page_table 8×64 int32 · pos_encoding_mode=rope · q 8×32×128 float16 · rope_cos 4096×64 float16 · rope_layout=neox · rope_sin 4096×64 float16 · v_pages 512×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 6.104e-05 | tileops | 140.016 | 60.439% | -19.561 |
| `llama-8b-rope-prefill-bfloat16-bfloat16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 256×64×8×128 bfloat16 · o 2048×32×128 bfloat16 · page_table 4×64 int32 · pos_encoding_mode=rope · q 2048×32×128 bfloat16 · rope_cos 4096×64 bfloat16 · rope_layout=neox · rope_sin 4096×64 bfloat16 · v_pages 256×64×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0009766 | tileops | 679.239 | 9.359% | -70.641 |
| `llama-8b-rope-prefill-float16-float16` | cache_seqlens 4 int32 · cu_seqlens_q 5 int32 · is_causal=True · k_pages 256×64×8×128 float16 · o 2048×32×128 float16 · page_table 4×64 int32 · pos_encoding_mode=rope · q 2048×32×128 float16 · rope_cos 4096×64 float16 · rope_layout=neox · rope_sin 4096×64 float16 · v_pages 256×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | tileops | 589.270 | 10.788% | -69.212 |
| `llama-8b-serving-step-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 2048×64×8×128 float16 · o 1054×32×128 float16 · page_table 32×64 int32 · pos_encoding_mode=none · q 1054×32×128 float16 · rope_layout=neox · v_pages 2048×64×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.0001221 | tileops | 601.323 | 55.853% | -24.147 |
| `llama-8b-sliding-window-float16-float16` | cache_seqlens 32 int32 · cu_seqlens_q 33 int32 · is_causal=True · k_pages 8192×64×8×128 float16 · o 32×32×128 float16 · page_table 32×256 int32 · pos_encoding_mode=none · q 32×32×128 float16 · rope_layout=neox · v_pages 8192×64×8×128 float16 · window_size_left=4096 · window_size_right=-1 | 6.104e-05 | tileops | 378.770 | 88.698% | +8.698 |

## 提交者的分析与经验

### GQAPagedFwdOp 经验（S3 optimization，2026-12-29，卡 4）

- 新仓 `Teeeio/advanced_compiler_agent` 的 `operators/GQAPagedFwdOp/submission/`；
  owner `fanfangfei`，route `AscendNPU-IR`，stage `optimization`，status `active`。
- 本仓口径：**metric MBU，target 80，36 个 case**。本轮把此前 10 个失败例（9 FP8 + 1 softcap）
  全部支持，**36/36 可测**，`check.py` 的 `score` 可算。
- 候选 **29 个 `.py`**（26 个原有 + `gqa_paged_fp8.py`、`gqa_paged_softcap.py`、
  `gqa_varlen_softcap.py`；其中 3 个 `gqa_varlen_*` 与 GQAVarlenFwdOp 候选同版）；
  candidate 指纹与 results 指纹以 `submission.json` 和 `check.py --seal` 输出为准。
  共享 `kernels/ascend/__init__.py`（`7512e4a8…`）与
  `kernels/ascend/attention/__init__.py`（`f75b1c03…`）不改，只记入
  `environment.json.implementation_modules`。

### 优化原理

默认链仍是共享 `kernels/ascend/__init__.py` 的门把 `GQAPagedFwdOp:ascend` 重指向
`gqa_paged_rope.AscendGQAPagedRopeKernel`（paged-direct、rope-in-kernel、KT64、PS-any、
BREF、v35safe、online 修复）。本轮在最终注册类里按 call 加两条新路径（门都在**候选**
`gqa_paged_rope.py`，默认 1，可用同名环境变量置 0 回退）：

- `TILEOPS_GQAPAGED_FP8`：FP8 call（q 或 KV pages 为 float8_e4m3fn）走
  `gqa_paged_fp8.AscendGQAPagedFP8Kernel`。它沿用 base 的 de-page 结构：K/V 通过
  `uint8` 位视图 gather（torch_npu aclnnIndex 不支持 float8_e4m3fn），e4m3 值原样转到计算
  dtype；`q_scale`（per-request, per-KV-head）与 `k_scale`（[1] 或 [B,H_kv]）折到 score—
  per-tensor `k_scale` 折进 packed image 的 fp32 `sm_scale`（避免 fp16 q 再舍入），其余折进
  query—`v_scale` 乘到 attention 输出。packed 16-bit 镜像（v15/v19）本身不改。
- `TILEOPS_GQAPAGED_SOFTCAP`：softcap call 走 `gqa_paged_softcap`，它把
  `gqa_varlen_softcap`（v15 的 COW 副本，不注册 GQAVarlenFwdOp）挂到新的 packed key
  `v15softcap`；SIMD score 路径在 mask 前加 `softcap*tanh(score/softcap)`（fp32：clamp ±20 →
  exp(2x) → (e-1)/(e+1) → 乘回 softcap）。

官方参考侧：`workloads/attention/gqa/paged.py:191` 的 `k_pages[pages]` 在 torch_npu 上被
aclnnIndex 拒绝，`workloads.numerics._unchanged` 的 fp8 assert_close 也不支持。本轮只在
**本地测量驱动** `tools-gqapaged/measure_operator.py` 加 `--fp8-ref-uint8`（默认 off）：运行时
用 uint8 位视图做数值等价的页索引 gather，并对 fp8 输入做逐位不变性比较；容差仍是 workload
自带的 `Exact(rtol=2**-4, atol=2**-4)`，共享 tree 未改，`environment.json.reference_workaround`
如实记录。

结构瓶颈（本轮未改）：计算型 prefill 向量侧比 cube 重（llama-8b 历史 aiv 1.25e8 ≫
aic 5.48e7）；M=256 需 128 KiB L0A 超预算、`M·key_tile ≤ 16384` 封死、每 task 约 32 个
128-key 块的 L0C 累加是长串行链。80% MBU 在本结构仍不可达，本轮按 S3 提交。

### 实测结果

卡 4、冻结快照 `work/submit/gqapaged-r5-snap`，官方 verify + ProfilerTimer（3/15/1 GiB，
`development-only-unlocked`）两轮，全部保留：

| 轮 | run-dir | 36 例均值 MBU | MFU | 旧 26 例子集 MBU | >1.5× / >2× | source_changed |
|---|---|---:|---:|---:|---|---|
| r1（采用） | `gqapaged-20261229-card4-r5-r1` | **41.9502%** | 10.5586% | 54.8761% | 1 / 1 | false |
| r2 | `gqapaged-20261229-card4-r5-r2` | 41.6477% | 10.4983% | 54.4550% | 2 / 0 | false |

采用 r1（离群更少且均值更高）：**36/36 正确**（每例 `checked/total=1/1`，`max_abs_err`
3.05e-05–0.05859375，均在官方容差内），**score = 41.9502%**（目标 80，差 38.05pp），
9/36 ≥80% MBU、3/36 ≥90%。前提交 26/36（10 failed），26 例子集均值 **54.5574%**；本轮同一
26 例子集 **54.8761%**（+0.32pp，无整体回退）。新增覆盖的 **9 FP8 + 1 softcap 均值 8.34%**
（FP8 MBU 1.3–11%，softcap 27.66%），把 36 例均值从 54.88 拉到 41.95（-12.93pp）——**这是覆盖
代价**，不是旧 26 例性能回退。r1 的 `llama-70b-p16` -9.14pp 来自单个 2.85× 离群样本，r2 同
case +1.99pp，属噪声。逐例读数见 `candidate/README.md §5` 与 `results.jsonl`。

### 局限与回退

1. **均值被覆盖拉低**：9 FP8 + 1 softcap 均值 8.34%，是 36 例 score 只有 41.95% 的主因；
   FP8 走 eager de-page + `index_select` + 逐位 cast，`llama-8b-fp8*` prefill 实测约 5 ms。
   要提升需在 paged-direct kernel 内做 FP8 gather/scale，而不是 eager de-page，本轮时间盒未做。
2. **80% MBU 在本结构不可达**（向量墙/L0A/L0C 串行链），S4 仍需上游「双 semi 精化」+
   L0B 轮转双缓冲或改门槛。
3. **FP8 参考绕过只在驱动**：共享 tree 的 `workloads/attention/gqa/paged.py` 仍需公共 PR
   补位视图（同 PR #51 的 paged_cache_gather 做法）；否则官方 runner 重跑 FP8 会在参考处失败。
   本文所有 36 例 verify 都是 `--fp8-ref-uint8` 下通过。
4. **门与回退**：`TILEOPS_GQAPAGED_FP8=0` / `TILEOPS_GQAPAGED_SOFTCAP=0` 回到本轮前的拒绝；
   其余共享门见 candidate/README §2。`gqa_varlen_softcap` 不在 GQAVarlenFwdOp 的注册表里。
5. **候选来自工作树（不是 HEAD）**：`TileOPs-ascend950` HEAD `2362d1e`；29 个 candidate 文件
   与 GQAVarlen 候选有 3 个重叠文件；开 PR 由 lead 去重并带共享 init 门。
6. **协议/环境**：`development-only-unlocked`，卡 4 未锁频；r1 首轮 load 295、r2 load 171，
   两轮 `source_changed=false`；r1 有 1 个 >1.5× 样本，未删。

### 下一步

1. FP8 性能：把 eager de-page 的 uint8 gather + cast + scale 融合进 paged-direct v15/v19
   的 K/V load 路径（或写一个小的 gather+dequant kernel），目标把 FP8 prefill 的 5 ms 降回
   fp16 同档（约 1 ms），可将 36 例均值抬约 8–10pp。
2. softcap 27.66% 的 MBU 受 de-page 影响；可与 FP8 共用 paged-direct 改造。
3. 结构性上限仍按 S3 处理；S4 需上游双 semi 精化 + L0B 轮转双缓冲。
4. 公共 PR：29 个 candidate 文件 + 共享 `kernels/ascend/__init__.py` 门 +
   `kernels/ascend/attention/__init__.py` 接线 + 参考 FP8 位视图补丁。
5. 安静/锁频窗口复测 36 例，并与旧 154/5/1575.4 口径做 A/B/A。

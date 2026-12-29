# PagedKVCacheWriteFwdOp

[项目进度](../README.md) · [提交材料 5f72ef41](https://github.com/Teeeio/advanced_compiler_agent/tree/5f72ef4176cdba838d07a04387f83c9cf10b18df/operators/PagedKVCacheWriteFwdOp/submission) · 2026-12-29

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 7 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 7 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧仓 perf6-final-c3merge 内核 sha256 91b86210…，含 paged_cache_write.py 与 perf_opt/_paged_cache_write_kernel.py），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### GPT-OSS-120B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-bfloat16-bfloat16` | k 256×8×64 bfloat16 · k_pages 4096×16×8×64 bfloat16 · slot_mapping 256 int64 · v 256×8×64 bfloat16 · v_pages 4096×16×8×64 bfloat16 | — | 未提交 | — | — | — |

### Llama 8B · 共 3 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16-bfloat16` | k 64×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 64 int64 · v 64×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-decode-float16-float16` | k 64×8×128 float16 · k_pages 4096×16×8×128 float16 · slot_mapping 64 int64 · v 64×8×128 float16 · v_pages 4096×16×8×128 float16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-bfloat16-bfloat16` | k 8192×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 8192 int64 · v 8192×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | — | 未提交 | — | — | — |

### 通用场景 · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `odd-tokens-and-page-float16-float16` | k 7×2×64 float16 · k_pages 5×7×2×64 float16 · slot_mapping 7 int64 · v 7×2×64 float16 · v_pages 5×7×2×64 float16 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-fp8-bfloat16-float8_e4m3fn` | k 4096×4×128 bfloat16 · k_pages 4096×16×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 4096 int64 · v 4096×4×128 bfloat16 · v_pages 4096×16×4×128 float8_e4m3fn · v_scale 1 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-fp8-fp16-float16-float8_e4m3fn` | k 1024×4×128 float16 · k_pages 512×32×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 1024 int64 · v 1024×4×128 float16 · v_pages 512×32×4×128 float8_e4m3fn · v_scale 1 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。

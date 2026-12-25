# DSADenseFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/DSADenseFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 17 例 · 平均 MFU ≥ 50%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py DSADenseFwdOp --describe`


### DeepSeek-V3.2 · 0/4 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-kv2k-bfloat16` | dim_tail=64 · indices 1×1024×1×2048 int32 · is_causal=True · kv 1×2048×1×576 bfloat16 · o 1×1024×128×512 bfloat16 · q 1×1024×128×576 bfloat16 · q_start_index_s=1024 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv2k-float16` | dim_tail=64 · indices 1×1024×1×2048 int32 · is_causal=True · kv 1×2048×1×576 float16 · o 1×1024×128×512 float16 · q 1×1024×128×576 float16 · q_start_index_s=1024 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv4k-bfloat16` | dim_tail=64 · indices 1×512×1×1024 int32 · is_causal=True · kv 1×4096×1×576 bfloat16 · o 1×512×128×512 bfloat16 · q 1×512×128×576 bfloat16 · q_start_index_s=512 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv4k-float16` | dim_tail=64 · indices 1×512×1×1024 int32 · is_causal=True · kv 1×4096×1×576 float16 · o 1×512×128×512 float16 · q 1×512×128×576 float16 · q_start_index_s=512 · stride_kv=1 | — | 未提交 | — | — | — |

### 通用场景 · 0/13 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mla-d512-h128-kv32k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×32768×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv48k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×49152×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=45056 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv64k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×65536×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv8k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×8192×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv32k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×32768×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv48k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×49152×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=45056 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv64k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×65536×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv8k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×8192×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv128k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×131072×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=126976 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv32k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×32768×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv64k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×65536×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv8k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×8192×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv96k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×98304×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=94208 · stride_kv=1 | — | 未提交 | — | — | — |

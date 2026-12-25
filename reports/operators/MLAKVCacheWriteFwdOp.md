# MLAKVCacheWriteFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MLAKVCacheWriteFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 6 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MLAKVCacheWriteFwdOp --describe`


### DeepSeek-V3 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-bfloat16-bfloat16` | fuse_rope=False · k_pe 64×64 bfloat16 · kv_c 64×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · rope_layout=neox · slot_mapping 64 int64 | — | 未提交 | — | — | — |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | cos_sin_cache 163840×64 float32 · fuse_rope=True · k_pe 4096×64 bfloat16 · kv_c 4096×512 bfloat16 · kv_cache 2048×64×576 float8_e4m3fn · positions 4096 int64 · rope_layout=interleaved · scale 1 float32 · slot_mapping 4096 int64 | — | 未提交 | — | — | — |
| `ds-v3-prefill-bfloat16-bfloat16` | fuse_rope=False · k_pe 16384×64 bfloat16 · kv_c 16384×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · rope_layout=neox · slot_mapping 16384 int64 | — | 未提交 | — | — | — |
| `ds-v3-prefill-float16-float16` | fuse_rope=False · k_pe 16384×64 float16 · kv_c 16384×512 float16 · kv_cache 2048×64×576 float16 · rope_layout=neox · slot_mapping 16384 int64 | — | 未提交 | — | — | — |

### Kimi K2 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | cos_sin_cache 131072×64 bfloat16 · fuse_rope=True · k_pe 128×64 bfloat16 · kv_c 128×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · positions 128 int64 · rope_layout=interleaved · slot_mapping 128 int64 | — | 未提交 | — | — | — |

### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | cos_sin_cache 64×64 float16 · fuse_rope=True · k_pe 7×64 float16 · kv_c 7×512 float16 · kv_cache 5×7×576 float8_e4m3fn · positions 7 int64 · rope_layout=neox · scale 1 float32 · slot_mapping 7 int64 | — | 未提交 | — | — | — |

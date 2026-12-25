# RMSNormFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/RMSNormFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 34 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py RMSNormFwdOp --describe`


### 通用场景 · 0/31 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-13b-prefill-bfloat16` | normalized_shape=[5120] · output 2048×5120 bfloat16 · weight 5120 bfloat16 · x 2048×5120 bfloat16 | — | 未提交 | — | — | — |
| `llama-405b-decode-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 1×16384 bfloat16 · weight 16384 bfloat16 · x 1×16384 bfloat16 | — | 未提交 | — | — | — |
| `llama-405b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 2048×16384 bfloat16 · weight 16384 bfloat16 · x 2048×16384 bfloat16 | — | 未提交 | — | — | — |
| `llama-405b-prefill-float16` | eps=1e-06 · normalized_shape=[16384] · output 2048×16384 float16 · weight 16384 float16 · x 2048×16384 float16 | — | 未提交 | — | — | — |
| `llama-70b-decode-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 1×8192 bfloat16 · weight 8192 bfloat16 · x 1×8192 bfloat16 | — | 未提交 | — | — | — |
| `llama-70b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 2048×8192 bfloat16 · weight 8192 bfloat16 · x 2048×8192 bfloat16 | — | 未提交 | — | — | — |
| `llama-70b-prefill-float16` | eps=1e-06 · normalized_shape=[8192] · output 2048×8192 float16 · weight 8192 float16 · x 2048×8192 float16 | — | 未提交 | — | — | — |
| `qk-norm-head-bfloat16` | normalized_shape=[128] · output 4×2048×128 bfloat16 · x 4×2048×128 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-1024-bfloat16` | eps=1e-06 · normalized_shape=[1024] · output 32768×1024 bfloat16 · weight 1024 bfloat16 · x 32768×1024 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-1024-float16` | eps=1e-06 · normalized_shape=[1024] · output 32768×1024 float16 · weight 1024 float16 · x 32768×1024 float16 | — | 未提交 | — | — | — |
| `quack-throughput-131072-bfloat16` | eps=1e-06 · normalized_shape=[131072] · output 16384×131072 bfloat16 · weight 131072 bfloat16 · x 16384×131072 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-131072-float16` | eps=1e-06 · normalized_shape=[131072] · output 16384×131072 float16 · weight 131072 float16 · x 16384×131072 float16 | — | 未提交 | — | — | — |
| `quack-throughput-16384-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 32768×16384 bfloat16 · weight 16384 bfloat16 · x 32768×16384 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-16384-float16` | eps=1e-06 · normalized_shape=[16384] · output 32768×16384 float16 · weight 16384 float16 · x 32768×16384 float16 | — | 未提交 | — | — | — |
| `quack-throughput-2048-bfloat16` | eps=1e-06 · normalized_shape=[2048] · output 32768×2048 bfloat16 · weight 2048 bfloat16 · x 32768×2048 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-2048-float16` | eps=1e-06 · normalized_shape=[2048] · output 32768×2048 float16 · weight 2048 float16 · x 32768×2048 float16 | — | 未提交 | — | — | — |
| `quack-throughput-256-bfloat16` | eps=1e-06 · normalized_shape=[256] · output 32768×256 bfloat16 · weight 256 bfloat16 · x 32768×256 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-256-float16` | eps=1e-06 · normalized_shape=[256] · output 32768×256 float16 · weight 256 float16 · x 32768×256 float16 | — | 未提交 | — | — | — |
| `quack-throughput-262144-bfloat16` | eps=1e-06 · normalized_shape=[262144] · output 8192×262144 bfloat16 · weight 262144 bfloat16 · x 8192×262144 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-262144-float16` | eps=1e-06 · normalized_shape=[262144] · output 8192×262144 float16 · weight 262144 float16 · x 8192×262144 float16 | — | 未提交 | — | — | — |
| `quack-throughput-32768-bfloat16` | eps=1e-06 · normalized_shape=[32768] · output 32768×32768 bfloat16 · weight 32768 bfloat16 · x 32768×32768 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-32768-float16` | eps=1e-06 · normalized_shape=[32768] · output 32768×32768 float16 · weight 32768 float16 · x 32768×32768 float16 | — | 未提交 | — | — | — |
| `quack-throughput-4096-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 32768×4096 bfloat16 · weight 4096 bfloat16 · x 32768×4096 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-4096-float16` | eps=1e-06 · normalized_shape=[4096] · output 32768×4096 float16 · weight 4096 float16 · x 32768×4096 float16 | — | 未提交 | — | — | — |
| `quack-throughput-512-bfloat16` | eps=1e-06 · normalized_shape=[512] · output 32768×512 bfloat16 · weight 512 bfloat16 · x 32768×512 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-512-float16` | eps=1e-06 · normalized_shape=[512] · output 32768×512 float16 · weight 512 float16 · x 32768×512 float16 | — | 未提交 | — | — | — |
| `quack-throughput-65536-bfloat16` | eps=1e-06 · normalized_shape=[65536] · output 32768×65536 bfloat16 · weight 65536 bfloat16 · x 32768×65536 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-65536-float16` | eps=1e-06 · normalized_shape=[65536] · output 32768×65536 float16 · weight 65536 float16 · x 32768×65536 float16 | — | 未提交 | — | — | — |
| `quack-throughput-8192-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 32768×8192 bfloat16 · weight 8192 bfloat16 · x 32768×8192 bfloat16 | — | 未提交 | — | — | — |
| `quack-throughput-8192-float16` | eps=1e-06 · normalized_shape=[8192] · output 32768×8192 float16 · weight 8192 float16 · x 32768×8192 float16 | — | 未提交 | — | — | — |
| `qwen3-8b-qk-norm-decode-bfloat16` | eps=1e-06 · normalized_shape=[128] · output 1×32×128 bfloat16 · weight 128 bfloat16 · x 1×32×128 bfloat16 | — | 未提交 | — | — | — |

### Llama 8B · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 1×4096 bfloat16 · weight 4096 bfloat16 · x 1×4096 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 2048×4096 bfloat16 · weight 4096 bfloat16 · x 2048×4096 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-float16` | eps=1e-06 · normalized_shape=[4096] · output 2048×4096 float16 · weight 4096 float16 · x 2048×4096 float16 | — | 未提交 | — | — | — |

# GemmFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GemmFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 20 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GemmFwdOp --describe`


### DeepSeek-V3 · 0/14 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-down-bfloat16` | a 128×2048 bfloat16 · b 7168×2048 bfloat16 · d 128×7168 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-decode-qkv-a-bfloat16` | a 128×7168 bfloat16 · b 2112×7168 bfloat16 · d 128×2112 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m1-qkv-a-bfloat16` | a 1×7168 bfloat16 · b 2112×7168 bfloat16 · d 1×2112 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m16-mlp-up-bfloat16` | a 16×7168 bfloat16 · b 4096×7168 bfloat16 · d 16×4096 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m2-qkv-a-bfloat16` | a 2×7168 bfloat16 · b 2112×7168 bfloat16 · d 2×2112 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m32-mlp-up-bfloat16` | a 32×7168 bfloat16 · b 4096×7168 bfloat16 · d 32×4096 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m64-down-bfloat16` | a 64×2048 bfloat16 · b 7168×2048 bfloat16 · d 64×7168 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-m96-qkv-a-bfloat16` | a 96×7168 bfloat16 · b 2112×7168 bfloat16 · d 96×2112 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-down-bfloat16` | a 4096×2048 bfloat16 · b 7168×2048 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-mlp-up-bfloat16` | a 4096×7168 bfloat16 · b 4096×7168 bfloat16 · d 4096×4096 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-mlp-up-float16` | a 4096×7168 float16 · b 4096×7168 float16 · d 4096×4096 float16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-o-proj-bfloat16` | a 4096×16384 bfloat16 · b 7168×16384 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-q-b-bfloat16` | a 4096×1536 bfloat16 · b 24576×1536 bfloat16 · d 4096×24576 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `ds-v3-prefill-qkv-a-bfloat16` | a 4096×7168 bfloat16 · b 2112×7168 bfloat16 · d 4096×2112 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |

### 通用场景 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-8b-down-prefill-bfloat16` | a 128×12288 bfloat16 · b 4096×12288 bfloat16 · d 128×4096 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `qwen3-8b-gate-up-b32-bfloat16` | a 32×4096 bfloat16 · b 24576×4096 bfloat16 · d 32×24576 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `qwen3-8b-gate-up-decode-bfloat16` | a 1×4096 bfloat16 · b 24576×4096 bfloat16 · d 1×24576 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |
| `square-1k-bfloat16` | a 1024×1024 bfloat16 · b 1024×1024 bfloat16 · d 1024×1024 bfloat16 · trans_a=False · trans_b=False | — | 未提交 | — | — | — |
| `square-1k-float16` | a 1024×1024 float16 · b 1024×1024 float16 · d 1024×1024 float16 · trans_a=False · trans_b=False | — | 未提交 | — | — | — |
| `vit-l16-in21k-head-bfloat16` | a 256×1024 bfloat16 · b 21843×1024 bfloat16 · d 256×21843 bfloat16 · trans_a=False · trans_b=True | — | 未提交 | — | — | — |

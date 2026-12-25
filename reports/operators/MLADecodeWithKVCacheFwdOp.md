# MLADecodeWithKVCacheFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MLADecodeWithKVCacheFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 26 例 · 平均 MFU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MLADecodeWithKVCacheFwdOp --describe`


### 通用场景 · 0/20 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v2-32k-bfloat16` | k 8×32768×1×512 bfloat16 · k_pe 8×32768×1×64 bfloat16 · o 8×128×512 bfloat16 · q 8×128×512 bfloat16 · q_pe 8×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v2-32k-float16` | k 8×32768×1×512 float16 · k_pe 8×32768×1×64 float16 · o 8×128×512 float16 · q 8×128×512 float16 · q_pe 8×128×64 float16 | — | 未提交 | — | — | — |
| `ds-v2-4k-bfloat16` | k 32×4096×1×512 bfloat16 · k_pe 32×4096×1×64 bfloat16 · o 32×128×512 bfloat16 · q 32×128×512 bfloat16 · q_pe 32×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v2-4k-float16` | k 32×4096×1×512 float16 · k_pe 32×4096×1×64 float16 · o 32×128×512 float16 · q 32×128×512 float16 · q_pe 32×128×64 float16 | — | 未提交 | — | — | — |
| `mla-b128-16384-bfloat16` | k 128×16384×1×512 bfloat16 · k_pe 128×16384×1×64 bfloat16 · o 128×128×512 bfloat16 · q 128×128×512 bfloat16 · q_pe 128×128×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-b128-16384-float16` | k 128×16384×1×512 float16 · k_pe 128×16384×1×64 float16 · o 128×128×512 float16 · q 128×128×512 float16 · q_pe 128×128×64 float16 | — | 未提交 | — | — | — |
| `mla-b128-32768-bfloat16` | k 128×32768×1×512 bfloat16 · k_pe 128×32768×1×64 bfloat16 · o 128×128×512 bfloat16 · q 128×128×512 bfloat16 · q_pe 128×128×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-b128-32768-float16` | k 128×32768×1×512 float16 · k_pe 128×32768×1×64 float16 · o 128×128×512 float16 · q 128×128×512 float16 · q_pe 128×128×64 float16 | — | 未提交 | — | — | — |
| `mla-b128-4096-bfloat16` | k 128×4096×1×512 bfloat16 · k_pe 128×4096×1×64 bfloat16 · o 128×128×512 bfloat16 · q 128×128×512 bfloat16 · q_pe 128×128×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-b128-4096-float16` | k 128×4096×1×512 float16 · k_pe 128×4096×1×64 float16 · o 128×128×512 float16 · q 128×128×512 float16 · q_pe 128×128×64 float16 | — | 未提交 | — | — | — |
| `mla-b128-8192-bfloat16` | k 128×8192×1×512 bfloat16 · k_pe 128×8192×1×64 bfloat16 · o 128×128×512 bfloat16 · q 128×128×512 bfloat16 · q_pe 128×128×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-b128-8192-float16` | k 128×8192×1×512 float16 · k_pe 128×8192×1×64 float16 · o 128×128×512 float16 · q 128×128×512 float16 · q_pe 128×128×64 float16 | — | 未提交 | — | — | — |
| `mla-tp-b1-bfloat16` | k 1×4096×1×512 bfloat16 · k_pe 1×4096×1×64 bfloat16 · o 1×64×512 bfloat16 · q 1×64×512 bfloat16 · q_pe 1×64×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-tp-b1-float16` | k 1×4096×1×512 float16 · k_pe 1×4096×1×64 float16 · o 1×64×512 float16 · q 1×64×512 float16 · q_pe 1×64×64 float16 | — | 未提交 | — | — | — |
| `mla-tp-b2-bfloat16` | k 2×4096×1×512 bfloat16 · k_pe 2×4096×1×64 bfloat16 · o 2×64×512 bfloat16 · q 2×64×512 bfloat16 · q_pe 2×64×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-tp-b2-float16` | k 2×4096×1×512 float16 · k_pe 2×4096×1×64 float16 · o 2×64×512 float16 · q 2×64×512 float16 · q_pe 2×64×64 float16 | — | 未提交 | — | — | — |
| `mla-tp-b6-bfloat16` | k 6×4096×1×512 bfloat16 · k_pe 6×4096×1×64 bfloat16 · o 6×64×512 bfloat16 · q 6×64×512 bfloat16 · q_pe 6×64×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-tp-b6-float16` | k 6×4096×1×512 float16 · k_pe 6×4096×1×64 float16 · o 6×64×512 float16 · q 6×64×512 float16 · q_pe 6×64×64 float16 | — | 未提交 | — | — | — |
| `mla-tp-b64-bfloat16` | k 64×4096×1×512 bfloat16 · k_pe 64×4096×1×64 bfloat16 · o 64×64×512 bfloat16 · q 64×64×512 bfloat16 · q_pe 64×64×64 bfloat16 | — | 未提交 | — | — | — |
| `mla-tp-b64-float16` | k 64×4096×1×512 float16 · k_pe 64×4096×1×64 float16 · o 64×64×512 float16 · q 64×64×512 float16 · q_pe 64×64×64 float16 | — | 未提交 | — | — | — |

### DeepSeek-V3 · 0/6 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-32k-bfloat16` | k 4×32768×1×512 bfloat16 · k_pe 4×32768×1×64 bfloat16 · o 4×128×512 bfloat16 · q 4×128×512 bfloat16 · q_pe 4×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-bfloat16` | k 16×4096×1×512 bfloat16 · k_pe 16×4096×1×64 bfloat16 · o 16×128×512 bfloat16 · q 16×128×512 bfloat16 · q_pe 16×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-serving-batch-bfloat16` | k 12×6144×1×512 bfloat16 · k_pe 12×6144×1×64 bfloat16 · o 12×128×512 bfloat16 · q 12×128×512 bfloat16 · q_pe 12×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-serving-batch-float16` | k 12×6144×1×512 float16 · k_pe 12×6144×1×64 float16 · o 12×128×512 float16 · q 12×128×512 float16 · q_pe 12×128×64 float16 | — | 未提交 | — | — | — |
| `ds-v3-single-request-bfloat16` | k 1×4096×1×512 bfloat16 · k_pe 1×4096×1×64 bfloat16 · o 1×128×512 bfloat16 · q 1×128×512 bfloat16 · q_pe 1×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-single-request-float16` | k 1×4096×1×512 float16 · k_pe 1×4096×1×64 float16 · o 1×128×512 float16 · q 1×128×512 float16 · q_pe 1×128×64 float16 | — | 未提交 | — | — | — |

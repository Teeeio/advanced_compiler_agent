# MLADecodeWithKVCacheFwdOp

[项目进度](../README.md) · [提交材料 8e9ff1a0](https://github.com/Teeeio/advanced_compiler_agent/tree/8e9ff1a014cb6f131d31f554c71effae5ad3030c/operators/MLADecodeWithKVCacheFwdOp/submission) · 2026-12-29

[![MLADecodeWithKVCacheFwdOp · MFU 与用例覆盖](../versions/MLADecodeWithKVCacheFwdOp/8e9ff1a014cb6f131d31f554c71effae5ad3030c.svg)](../versions/MLADecodeWithKVCacheFwdOp/8e9ff1a014cb6f131d31f554c71effae5ad3030c.svg)

**自动摘录**　本轮　本地最优 12-25 版（mla_decode.py）：balanced pair scheduler v1/v2… · 下一步　在合规 950PR 环境用官方 runner 对 26 例（先 ds-v2-4k-bfloat16…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 26 例待验证，尚无正确性或性能结论。

**下一步**　在合规 950PR 环境用官方 runner 对 26 例（先 ds-v2-4k-bfloat16、mla-b128-8192-bfloat16、mla-tp-b1-bfloat16）做 --verify-only 与 3/15/1 GiB 计时；确认新口径后按 S3 提交或按评审转交归属。

**提交说明**　本地最优 12-25 版（mla_decode.py）：balanced pair scheduler v1/v2、inline merge、flexible row-chunk finish、Stage2 SIMD 展开。历史开发口径 26 例平均 MFU 56.32% / MBU 65.21%（另一轮 56.15/64.91）；旧交付 12-09 基线 MFU 48.83% / MBU 57.08%，本版更优。catalog 原登记 liqianrui，尚未按新规范复测。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 20 例 · 暂无性能实测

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

### DeepSeek-V3 · 共 6 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-32k-bfloat16` | k 4×32768×1×512 bfloat16 · k_pe 4×32768×1×64 bfloat16 · o 4×128×512 bfloat16 · q 4×128×512 bfloat16 · q_pe 4×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-bfloat16` | k 16×4096×1×512 bfloat16 · k_pe 16×4096×1×64 bfloat16 · o 16×128×512 bfloat16 · q 16×128×512 bfloat16 · q_pe 16×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-serving-batch-bfloat16` | k 12×6144×1×512 bfloat16 · k_pe 12×6144×1×64 bfloat16 · o 12×128×512 bfloat16 · q 12×128×512 bfloat16 · q_pe 12×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-serving-batch-float16` | k 12×6144×1×512 float16 · k_pe 12×6144×1×64 float16 · o 12×128×512 float16 · q 12×128×512 float16 · q_pe 12×128×64 float16 | — | 未提交 | — | — | — |
| `ds-v3-single-request-bfloat16` | k 1×4096×1×512 bfloat16 · k_pe 1×4096×1×64 bfloat16 · o 1×128×512 bfloat16 · q 1×128×512 bfloat16 · q_pe 1×128×64 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-single-request-float16` | k 1×4096×1×512 float16 · k_pe 1×4096×1×64 float16 · o 1×128×512 float16 · q 1×128×512 float16 · q_pe 1×128×64 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`MLADecodeWithKVCacheFwdOp` 为 MLA decode（26 例，含 tp-b1/b2/b6/b64、b128-4k/8k/16k/32k、ds-v2/v3、serving/single-request）。12-23–12-25 版改动：① **balanced pair scheduler v2/v1**——把整 (batch,group) 单元分到 L=core/ht 个 lane，H=128 时同一单元两个 64-head tile 并行并共享 K tile 的 L2；余数单元切分、每核最多 1 片 FP32 partial（slot=core）；② **分段 merge / Stage2 SIMD 展开 / tp-b1 split 调优**（finish 12→6–10 µs）；③ **15 日小 batch 优化**：partial kernel 内用 AIV 跨核 barrier 后直接合并 FP32 partial 并写输出（inline merge，single-request 15.11→14.90 µs、tp-b1 11.97→11.61 µs、tp-b2 16.16→15.59 µs），以及 finish 的 flexible row-chunk（非 2 的幂任务分配、用满 56 AIV、避免 nsj=16 的两波）。

### 实测结果

历史开发口径（profiler 净设备时间，本地 `bench_mla.py`，MBU 分母 1.6 TB/s、MFU 分母 378.4704 TFLOP/s（与新仓固定峰值一致），卡 5，26 例算术平均，12-25）：平均 MFU **56.32%** / MBU **65.21%**（另一轮 56.15% / 64.91%，共享机噪声 ±0.3 pt），总时延 16.658 ms，相对基线几何平均约 1.09×；12-23 同协议为 56.49% / 65.29%。对照迁移 baseline：MFU 51.25% / MBU 59.57%；旧交付 12-09 历史复算为 MFU 48.83% / MBU 57.08%。分档：`tp-b64` MBU 92.0–92.2%、`mla-b128-4096-*` 80.3–80.5%、`mla-b128-8192-*` 82.5–82.6%；小 batch `mla-tp-b6` 60.8–62.9%、`mla-tp-b2` 37.3–37.7%、`mla-tp-b1` 26.4–27.1%、`single-request` 20.7%。正确性：pytest 36 passed / 1 skipped，14 个 BF16 manifest verify 全过。

### 局限与回退

- 小 batch 受 split-K partial 流量、单核 MTE2≈55 GB/s 与 launch 地板限制，量化证明 26 例等权平均 MBU 80% 在 28 核样片上不可达（现实天花板约 74–75%）；MFU 目标 90% 同样远。
- 已否决：flattened pipeline（1.65× 慢）、2-stage 流水、连续 job 分配（破坏 L2 配对 +58%）、balanced v1 用于 serving/single/tp-b1/b2/b6（1.07–1.40× 慢）、kl:2/L2 hint 微调等。
- 尚未按新 3/15/1 GiB 官方协议复测；当前工作副本未提交（只保留在本地树与快照）。catalog 原登记 owner=liqianrui。

### 下一步

先用官方 runner 验证 26 例并计时 `ds-v2-4k-bfloat16`、`mla-b128-8192-bfloat16`、`mla-tp-b1-bfloat16` 代表大/中/小档；若按新口径仍低于目标，按计划转 OpenTileIR 或用 `--clock-config` 锁频复核后收尾。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

# MoEGroupedGemmFP8FwdOp

[项目进度](../README.md) · [提交材料 188c7720](https://github.com/Teeeio/advanced_compiler_agent/tree/188c7720a4cb581d4d62649f866c658968d942fe/operators/MoEGroupedGemmFP8FwdOp/submission) · 2026-12-29

[![MoEGroupedGemmFP8FwdOp · MBU 与用例覆盖](../versions/MoEGroupedGemmFP8FwdOp/188c7720a4cb581d4d62649f866c658968d942fe.svg)](../versions/MoEGroupedGemmFP8FwdOp/188c7720a4cb581d4d62649f866c658968d942fe.svg)

**自动摘录**　本轮　本地最优 12-24 版（grouped_gemm_fp8.py）：B 权重 GM→L1 加… · 下一步　在官方环境验证 14 例（先 kimi-k2-dec-b64-down…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 14 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 14 例（先 kimi-k2-dec-b64-down、ds-v3-e8-up-masked）并按 3/15/1 GiB 协议计时；确认实际 HBM MBU 口径与目标后提交 S3/S4，若归属需原登记人处理则按评审意见转交。

**提交说明**　本地最优 12-24 版（grouped_gemm_fp8.py）：B 权重 GM→L1 加 l2_cache_ctrl=NOTALLOC_KEEP、自适应 K 流水 stages、E=16 tile_m=16。历史开发口径 14 例实际 HBM MBU 均值 83.18%（12 decode 90.59%），MFU 7.20%，冷时延合计 4841.1→4580.7 µs，32/32 正确；旧交付 C12 为 61.27% MBU。catalog 原登记 liqianrui，本版更优，尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 6 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-dec-b256-down` | a 32×256×2048 float8_e4m3fn · a_scale 32×256×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b256-up` | a 32×256×7168 float8_e4m3fn · a_scale 32×256×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b64-down` | a 32×64×2048 float8_e4m3fn · a_scale 32×64×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-dec-b64-up` | a 32×64×7168 float8_e4m3fn · a_scale 32×64×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×4096 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-e8-down-masked` | a 8×128×2048 float8_e4m3fn · a_scale 8×128×16 float32 · b 8×7168×2048 float8_e4m3fn · b_scale 8×56×16 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-e8-up-masked` | a 8×128×7168 float8_e4m3fn · a_scale 8×128×56 float32 · b 8×4096×7168 float8_e4m3fn · b_scale 8×32×56 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×4096 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 共 4 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-dec-b256-down` | a 48×256×2048 float8_e4m3fn · a_scale 48×256×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b256-up` | a 48×256×7168 float8_e4m3fn · a_scale 48×256×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b64-down` | a 48×64×2048 float8_e4m3fn · a_scale 48×64×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-dec-b64-up` | a 48×64×7168 float8_e4m3fn · a_scale 48×64×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×4096 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 4 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-dec-b256-down` | a 16×256×1536 float8_e4m3fn · a_scale 16×256×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b256-up` | a 16×256×4096 float8_e4m3fn · a_scale 16×256×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×3072 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b64-down` | a 16×64×1536 float8_e4m3fn · a_scale 16×64×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dec-b64-up` | a 16×64×4096 float8_e4m3fn · a_scale 16×64×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×3072 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`MoEGroupedGemmFP8FwdOp` 为 MoE grouped FP8 GEMM（14 例：12 个 decode + 2 个 e8 prefill）。12-24 版改动：① **B 权重 GM→L1 拷贝加 `l2_cache_ctrl="NOTALLOC_KEEP"`**——固定输入 graph replay 下默认策略会把 B 权重留进 L2，导致硬件 HBM 计数流量骤降；流式权重只读一次不占 L2，A/scales 仍用默认策略跨 n_tile 复用；② **自适应 K 流水**：`num_stages = 3 if (num_groups < 16 or k <= 2048) else 2`，短 K 与 prefill 更深流水，K=7168 decode 保持 2 级；③ **E=16 且 `max_m <= 64` 时 `tile_m=16`**，减少填充向量/输出工作。算子有效 token 稀疏、纯访存受限，MFU 天然低，验收看实际 HBM MBU。

### 实测结果

历史开发口径（本地复刻验收口径：32-call NPUGraph replay，msprof 硬件 HBM 计数，按 16 通道完整/异常剔除/覆盖率/相邻 idle 过滤取中位数；冷缓存 1 GiB flush、5 次中位数；物理卡 6 非正式卡 1）：14 例实际 HBM MBU 均值 **83.18%**（优化前 C12 61.27%，+21.9 pt），12 个 decode 均值 **90.59%**（82.80–95.19%），平均 MFU **7.20%**（P=756.94 TF），冷缓存总时延 4841.10→4580.73 µs（1.057×）。逐例：`kimi-k2-dec-b64-down` 80.67→94.81% MBU，`qwen3-235b-dec-b64-down` 1.39→84.94%，`ds-v3-e8-up-masked` 46.31→44.39%、`ds-v3-e8-down-masked` 18.17→32.99%（拖累均值）。正确性：32 passed / 0 failed（14 formal + 18 boundary），输出与基线逐位一致。旧交付 C12 在 `kimi-k2-dec-b64-down` 代表用例为 80.67% HBM MBU。

### 局限与回退

- e8 两个小流量 prefill 用例 MBU 仅 44.39%/32.99%，受 B 权重体积小（235/117 MB）与 graph replay 节点间隔/残留 L2 行限制。
- 已否决 `NOTALLOC_DROP`：可把 e8 MBU 提到 54.18/55.68%，但冷时延退化 15–20%，不采用；tile_n/k_group 扫描、连续块调度、AIV 预取、动态输出写、vmula 均无净收益。
- 新 catalog 目标为 MBU 90%，旧目标/台账为 80%；当前完整 14 例均值 83.18% 未达 90%，只能按 S3 申报。尚未按新 3/15/1 GiB 官方协议复测，且 `MoEGroupedGemmFP8FwdOp` 的官方逐例时长口径需与本地 HBM replay 对齐。

### 下一步

先用官方 runner 验证 14 例并计时 `kimi-k2-dec-b64-down`、`ds-v3-e8-up-masked`，确认官方 MBU 口径后按 S3 提交；若继续冲 90% 需改 e8 路径的权重加载/图节点调度，但应先确认 `NOTALLOC_KEEP` 在官方协议下的收益。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

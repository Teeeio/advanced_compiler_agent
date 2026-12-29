## 优化原理

`MoEGroupedGemmFP8FwdOp` 为 MoE grouped FP8 GEMM（14 例：12 个 decode + 2 个 e8 prefill）。12-24 版改动：① **B 权重 GM→L1 拷贝加 `l2_cache_ctrl="NOTALLOC_KEEP"`**——固定输入 graph replay 下默认策略会把 B 权重留进 L2，导致硬件 HBM 计数流量骤降；流式权重只读一次不占 L2，A/scales 仍用默认策略跨 n_tile 复用；② **自适应 K 流水**：`num_stages = 3 if (num_groups < 16 or k <= 2048) else 2`，短 K 与 prefill 更深流水，K=7168 decode 保持 2 级；③ **E=16 且 `max_m <= 64` 时 `tile_m=16`**，减少填充向量/输出工作。算子有效 token 稀疏、纯访存受限，MFU 天然低，验收看实际 HBM MBU。

## 实测结果

历史开发口径（本地复刻验收口径：32-call NPUGraph replay，msprof 硬件 HBM 计数，按 16 通道完整/异常剔除/覆盖率/相邻 idle 过滤取中位数；冷缓存 1 GiB flush、5 次中位数；物理卡 6 非正式卡 1）：14 例实际 HBM MBU 均值 **83.18%**（优化前 C12 61.27%，+21.9 pt），12 个 decode 均值 **90.59%**（82.80–95.19%），平均 MFU **7.20%**（P=756.94 TF），冷缓存总时延 4841.10→4580.73 µs（1.057×）。逐例：`kimi-k2-dec-b64-down` 80.67→94.81% MBU，`qwen3-235b-dec-b64-down` 1.39→84.94%，`ds-v3-e8-up-masked` 46.31→44.39%、`ds-v3-e8-down-masked` 18.17→32.99%（拖累均值）。正确性：32 passed / 0 failed（14 formal + 18 boundary），输出与基线逐位一致。旧交付 C12 在 `kimi-k2-dec-b64-down` 代表用例为 80.67% HBM MBU。

## 局限与回退

- e8 两个小流量 prefill 用例 MBU 仅 44.39%/32.99%，受 B 权重体积小（235/117 MB）与 graph replay 节点间隔/残留 L2 行限制。
- 已否决 `NOTALLOC_DROP`：可把 e8 MBU 提到 54.18/55.68%，但冷时延退化 15–20%，不采用；tile_n/k_group 扫描、连续块调度、AIV 预取、动态输出写、vmula 均无净收益。
- 新 catalog 目标为 MBU 90%，旧目标/台账为 80%；当前完整 14 例均值 83.18% 未达 90%，只能按 S3 申报。尚未按新 3/15/1 GiB 官方协议复测，且 `MoEGroupedGemmFP8FwdOp` 的官方逐例时长口径需与本地 HBM replay 对齐。

## 下一步

先用官方 runner 验证 14 例并计时 `kimi-k2-dec-b64-down`、`ds-v3-e8-up-masked`，确认官方 MBU 口径后按 S3 提交；若继续冲 90% 需改 e8 路径的权重加载/图节点调度，但应先确认 `NOTALLOC_KEEP` 在官方协议下的收益。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

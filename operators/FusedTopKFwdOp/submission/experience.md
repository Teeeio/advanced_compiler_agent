## 优化原理

`FusedTopKFwdOp` 为 MoE 路由的融合 top-k 选择（含可选 bias）。当前实现来自库内 v0.1.0 Ascend tuned 版本，本轮唯一有效改动是 `_MAX_BLOCKS` 上限 64→256，使 T=4096 的大用例能并行铺满更多 block（kernel 1.30–1.48×）；其余 6 个结构改动（如分组路由改写、fused 归约等）均实测否决，保留原结构。算子 manifest 算术强度仅 4.5–7.2 FLOP/B，瓶颈是 top-k 选择段 SIMT ALU/延迟与主机发射地板，而非 FLOP。

## 实测结果

历史开发口径（旧峰值，bench5，17/17 verified，12-01 最终评估）：平均 MFU events **0.036%** / cont **0.045%**，MBU events **1.27%** / cont **1.56%**（旧交付 MANIFEST 记录的 0.0287/0.0382、1.0/1.32 为更早一轮测量）；最高用例 `kimi-k2-t4096-bfloat16` 6.74% / 6.85% MBU（kernel 本体折算最高 11.6%）。14/17 例 kernel 本体仅 1.6–7 µs，events 含 ~20–27 µs 主机发射地板（23–30 µs 读数），只有 3 个 T=4096 用例反映设备表现。pytest 64 passed / 3 failed（3 个为改动前即存在的 E=100/33 非 32 倍数 CUDA fallback 用例）。

## 局限与回退

- 主机发射地板占主导，单靠 kernel 改动无法把平均值推到 90% MBU；小 T 用例需要改变调用方式/减少 launch 才可能有数量级变化。
- `_MAX_BLOCKS=256` 改动惠及大 T，但小 T 用例无收益且 grid 上限过高时无副作用；保留原 fallback 路径。
- 尚未按新 3/15/1 GiB 协议复测；新峰值 1.6 TB/s 下历史 MBU 数值还需按官方时延重算。

## 下一步

用官方 runner 验证 17 例并计时 `kimi-k2-t4096-bfloat16` 与 `ds-v3-grouped-t1-bfloat16`；确认新口径下是否仍被主机地板主导，再决定是否转 OpenTileIR 做多行融合/批量 kernel。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

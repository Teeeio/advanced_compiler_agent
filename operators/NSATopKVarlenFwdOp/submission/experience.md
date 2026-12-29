## 优化原理

`NSATopKVarlenFwdOp` 为 NSA varlen top-k attention 的 950PR 移植版（`nsa_topk_varlen.py`，共享 `nsa_common.py` 中的公共函数/常量）。当前实现与库内移植版一致，未做本轮独立算子级调优；输入为 varlen 序列的 prefill/ragged/wide-gqa/long-context 场景，核心计算为按 top-k 选择的稀疏 attention。

## 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5，10/10 verified，12-04）：平均 MFU events **3.314%** / cont **4.087%**，MBU events **7.32%** / cont **9.81%**；最好用例 `prefill-long-context-bfloat16` MFU 7.31%（22.1 TFLOP/s）。manifest 算术强度 31.5–247.8 FLOP/B，roofline 上限 16.6%–100%：`prefill-8x1k` 上限 16.6% 当前 1.40%，`prefill-long-context` 上限 100% 当前 7.31%，需 11.6× 才能到 90%。

## 局限与回退

- 当前是库内移植版，未做针对 top-k 选择、稀疏 gather 或 Cube 复用的深度优化；多数小 AI 用例被 roofline 直接排除 90%。
- 依赖共享 `nsa_common.py` 与 call_spec；未在本候选包内重复（属于公共模块）。
- 尚未按新 3/15/1 GiB 协议复测。

## 下一步

先用官方 runner 验证 10 例并计时 `prefill-long-context-bfloat16` 与 `prefill-8x1k-bfloat16` 建立 S2 基线；随后重点优化 long-context（90% 可行但差 11.6×）或按路线计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

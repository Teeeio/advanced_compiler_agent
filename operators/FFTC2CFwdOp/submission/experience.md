## 优化原理

`FFTC2CFwdOp` 为 1D 复数 FFT C2C，按 Stockham autosort radix-2 DIF 实现：n≤2^13 单 launch，2^14–2^26 用两因子 four-step（2 launch）；complex128 的 2 个官方用例走 `_complex128.py` 中的回退/分解路径。当前版本是正确性优先的 950PR 移植版（每级 `T.Parallel` 元素级蝶形 + 索引映射），未做手工向量 pattern/DMA 调优或 autotune。

## 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5，10 用例含 2 个 complex128）：平均 MFU events **0.098%** / cont **0.130%**，MBU events **6.41%** / cont **8.41%**；最好用例 `shortconv-64-complex64` MFU events 0.236%、`fnet-512-complex64` 0.168%。manifest 算术强度 1.88–5.0 FLOP/B，对应 MFU roofline 上限 0.99–2.65%，90% 超出上限 1–2 个数量级，属豁免级差距而非实现差距。注：旧交付 MANIFEST 记录为更早一版测量（mbu 6.41 / mfu 0.098），本版按 12-04 最终评估口径。

## 局限与回退

- 正确性优先实现未做 950PR 手工向量化，单用例与 roofline 上限仍有 1–2 数量级空间，但即使达到上限也远低于 90%。
- complex128 两个用例依赖 `_complex128.py`；修改 c2c.py 时需保持该依赖可用。
- 历史 910B3 调优数据属于另一平台/口径，未沿用。本轮尚未按新 3/15/1 GiB 协议复测。

## 下一步

先按新规范验证 10 例并计时 `fnet-512-complex64` / `scientific-1m-complex128` 建立 S2 基线；由于 roofline 已排除 90%，按路线切换计划转入 OpenTileIR 评估向量层面板与多级融合。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

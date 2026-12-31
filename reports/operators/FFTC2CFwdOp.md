# FFTC2CFwdOp

[项目进度](../README.md) · [提交材料 1e21bdb1](https://github.com/Teeeio/advanced_compiler_agent/tree/1e21bdb1dc1cd328a161a229c5079023b8d0c549/operators/FFTC2CFwdOp/submission) · 2026-12-29

[![FFTC2CFwdOp · MBU 与用例覆盖](../versions/FFTC2CFwdOp/1e21bdb1dc1cd328a161a229c5079023b8d0c549.svg)](../versions/FFTC2CFwdOp/1e21bdb1dc1cd328a161a229c5079023b8d0c549.svg)

**自动摘录**　本轮　12-04 版 FFT C2C 实现（c2c.py 及 complex128 依赖） · 下一步　在官方环境验证 10 例（先 fnet-512-complex64…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 10 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 10 例（先 fnet-512-complex64、scientific-1m-complex128），确认 complex128 回退路径，再做 3/15/1 GiB 计时；若仍远低于目标按计划转 OpenTileIR。

**提交说明**　12-04 版 FFT C2C 实现（c2c.py 及 complex128 依赖）。历史开发口径 10 例 MBU events 6.41% / cont 8.41%，MFU events 0.098% / cont 0.13%（旧峰值 1.586 TB/s / 299.27 TOp/s）；AI 1.88–5.0 FLOP/B，roofline 上限 0.99–2.65%，远离 90%。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 10 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `fnet-512-complex64` | input 4096×512 complex64 · output 4096×512 complex64 | — | 未提交 | — | — | — |
| `latency-4k-complex64` | input 4096 complex64 · output 4096 complex64 | — | 未提交 | — | — | — |
| `longconv-16k-complex64` | input 64×16384 complex64 · output 64×16384 complex64 | — | 未提交 | — | — | — |
| `longconv-64k-complex64` | input 8×65536 complex64 · output 8×65536 complex64 | — | 未提交 | — | — | — |
| `scientific-1m-complex128` | input 4×1048576 complex128 · output 4×1048576 complex128 | — | 未提交 | — | — | — |
| `shortconv-64-complex64` | input 65536×64 complex64 · output 65536×64 complex64 | — | 未提交 | — | — | — |
| `spectrogram-1k-b300-complex64` | input 300×1024 complex64 · output 300×1024 complex64 | — | 未提交 | — | — | — |
| `spectrogram-1k-complex64` | input 256×1024 complex64 · output 256×1024 complex64 | — | 未提交 | — | — | — |
| `throughput-4k-complex128` | input 64×4096 complex128 · output 64×4096 complex128 | — | 未提交 | — | — | — |
| `throughput-4k-complex64` | input 64×4096 complex64 · output 64×4096 complex64 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`FFTC2CFwdOp` 为 1D 复数 FFT C2C，按 Stockham autosort radix-2 DIF 实现：n≤2^13 单 launch，2^14–2^26 用两因子 four-step（2 launch）；complex128 的 2 个官方用例走 `_complex128.py` 中的回退/分解路径。当前版本是正确性优先的 950PR 移植版（每级 `T.Parallel` 元素级蝶形 + 索引映射），未做手工向量 pattern/DMA 调优或 autotune。

### 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5，10 用例含 2 个 complex128）：平均 MFU events **0.098%** / cont **0.130%**，MBU events **6.41%** / cont **8.41%**；最好用例 `shortconv-64-complex64` MFU events 0.236%、`fnet-512-complex64` 0.168%。manifest 算术强度 1.88–5.0 FLOP/B，对应 MFU roofline 上限 0.99–2.65%，90% 超出上限 1–2 个数量级，属豁免级差距而非实现差距。注：旧交付 MANIFEST 记录为更早一版测量（mbu 6.41 / mfu 0.098），本版按 12-04 最终评估口径。

### 局限与回退

- 正确性优先实现未做 950PR 手工向量化，单用例与 roofline 上限仍有 1–2 数量级空间，但即使达到上限也远低于 90%。
- complex128 两个用例依赖 `_complex128.py`；修改 c2c.py 时需保持该依赖可用。
- 历史 910B3 调优数据属于另一平台/口径，未沿用。本轮尚未按新 3/15/1 GiB 协议复测。

### 下一步

先按新规范验证 10 例并计时 `fnet-512-complex64` / `scientific-1m-complex128` 建立 S2 基线；由于 roofline 已排除 90%，按路线切换计划转入 OpenTileIR 评估向量层面板与多级融合。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

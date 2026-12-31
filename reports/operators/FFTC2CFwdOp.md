# FFTC2CFwdOp

[项目进度](../README.md) · [提交材料 27da3803](https://github.com/Teeeio/advanced_compiler_agent/tree/27da3803249cef95ab51aa952de275bb1c0ef318/operators/FFTC2CFwdOp/submission) · 2026-12-31

[![FFTC2CFwdOp · MBU 与用例覆盖](../versions/FFTC2CFwdOp/27da3803249cef95ab51aa952de275bb1c0ef318.svg)](../versions/FFTC2CFwdOp/27da3803249cef95ab51aa952de275bb1c0ef318.svg)

**自动摘录**　本轮　FFTC2CFwdOp 官方 10 例（10 例实测、verify 通过，0 例失败/未测）：官方 950PR… · 下一步　继续优化主瓶颈；本机无 clock-config，待锁频窗口复测；未测用例视优先级补充

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 待技术复核** · 负责人 duanyingjun · AscendNPU-IR

**本轮验证**　共 10 例，正确性通过 10 例。

**平均 MBU 7.631%**，距 90% 目标还差 82.369 个百分点。

已测 10 例中，0 例的 MBU 达到 90%。最低的两例依次为 `latency-4k-complex64`（0.196%）、`scientific-1m-complex128`（0.490%）。

**下一步**　继续优化主瓶颈；本机无 clock-config，待锁频窗口复测；未测用例视优先级补充。

**提交说明**　FFTC2CFwdOp 官方 10 例（10 例实测、verify 通过，0 例失败/未测）：官方 950PR 开发环境 py3.12.9/torch2.13.0+cpu/torch_npu2.13.0.rc1/TileLang0.1.15，3/15/1GiB，未锁频；主指标MBU 等权均值 7.63%（目标 90%）。

[本路线历史最佳 7.631%](https://github.com/Teeeio/advanced_compiler_agent/commit/27da3803249cef95ab51aa952de275bb1c0ef318)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 10/10 · MBU 7.631%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `fnet-512-complex64` | input 4096×512 complex64 · output 4096×512 complex64 | 3.058e-05 | ascend | 160.668 | 13.053% | -76.947 |
| `latency-4k-complex64` | input 4096 complex64 · output 4096 complex64 | 5.036e-05 | ascend | 20.907 | 0.196% | -89.804 |
| `longconv-16k-complex64` | input 64×16384 complex64 · output 64×16384 complex64 | 0.0002136 | ascend | 153.927 | 6.812% | -83.188 |
| `longconv-64k-complex64` | input 8×65536 complex64 · output 8×65536 complex64 | 0.0003662 | ascend | 93.879 | 5.585% | -84.415 |
| `scientific-1m-complex128` | input 4×1048576 complex128 · output 4×1048576 complex128 | 4.582e-12 | ascend | 17128.993 | 0.490% | -89.510 |
| `shortconv-64-complex64` | input 65536×64 complex64 · output 65536×64 complex64 | 1.552e-05 | ascend | 161.514 | 25.969% | -64.031 |
| `spectrogram-1k-b300-complex64` | input 300×1024 complex64 · output 300×1024 complex64 | 3.932e-05 | ascend | 36.630 | 8.387% | -81.613 |
| `spectrogram-1k-complex64` | input 256×1024 complex64 · output 256×1024 complex64 | 4.657e-05 | ascend | 29.733 | 8.817% | -81.183 |
| `throughput-4k-complex128` | input 64×4096 complex128 · output 64×4096 complex128 | 1.659e-13 | ascend | 683.916 | 0.767% | -89.233 |
| `throughput-4k-complex64` | input 64×4096 complex64 · output 64×4096 complex64 | 8.427e-05 | ascend | 42.039 | 6.236% | -83.764 |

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

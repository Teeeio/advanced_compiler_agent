# SSDChunkScanFwdOp

[项目进度](../README.md) · [提交材料 cce89b5f](https://github.com/Teeeio/advanced_compiler_agent/tree/cce89b5feab8c2ebd415ad1037cefe36cb769035/operators/SSDChunkScanFwdOp/submission) · 2026-12-31

[![SSDChunkScanFwdOp · MFU 与用例覆盖](../versions/SSDChunkScanFwdOp/cce89b5feab8c2ebd415ad1037cefe36cb769035.svg)](../versions/SSDChunkScanFwdOp/cce89b5feab8c2ebd415ad1037cefe36cb769035.svg)

**自动摘录**　本轮　历史状态按行连续读入后在片上转置，4/4 例通过 NPU 三轮检查。平均 MFU 从 OpenTileIR 初版… · 下一步　先用 780M FP16 分段测量向量准备、L1 搬运和矩阵乘，再验证跨块双缓冲，并核实输出写回量与验收分类

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 wuzhipeng · OpenTileIR · 用例版本 `ssd-scan-fused-1222`

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MFU 13.932%**，距 80% 目标还差 66.068 个百分点。

已测 4 例中，0 例的 MFU 达到 80%。最低的两例依次为 `mamba2-1p3b-float16`（13.450%）、`mamba2-780m-bfloat16`（13.964%）。

**下一步**　先用 780M FP16 分段测量向量准备、L1 搬运和矩阵乘，再验证跨块双缓冲，并核实输出写回量与验收分类。

**提交说明**　历史状态按行连续读入后在片上转置，4/4 例通过 NPU 三轮检查。平均 MFU 从 OpenTileIR 初版 5.281% 提至 13.932%，距 80% 还差 66.068 个百分点。

[同路线同用例历史最佳 13.932%](https://github.com/Teeeio/advanced_compiler_agent/commit/cce89b5feab8c2ebd415ad1037cefe36cb769035)

## 逐例记录

开发记录每例取样本耗时的中位数，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MFU 13.932%

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-780m-float16` | C 1×4096×1×128 float16 · cb 1×16×1×256×256 float16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float16 · prev_states 1×16×48×64×128 float32 · x 1×4096×48×64 float16 · y 1×4096×48×64 float32 | 0.0001427 | opentile_ascend | 121.472 | 14.013% | -65.987 |
| `mamba2-780m-bfloat16` | C 1×4096×1×128 bfloat16 · cb 1×16×1×256×256 bfloat16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 bfloat16 · prev_states 1×16×48×64×128 float32 · x 1×4096×48×64 bfloat16 · y 1×4096×48×64 float32 | 0.0009905 | opentile_ascend | 121.904 | 13.964% | -66.036 |
| `mamba2-2p7b-bfloat16` | C 4×2048×1×128 bfloat16 · cb 4×8×1×256×256 bfloat16 · dA_cumsum 4×80×8×256 float32 · dt 4×80×8×256 bfloat16 · prev_states 4×8×80×64×128 float32 · x 4×2048×80×64 bfloat16 · y 4×2048×80×64 float32 | 0.001116 | opentile_ascend | 396.812 | 14.299% | -65.701 |
| `mamba2-1p3b-float16` | C 2×32768×1×128 float16 · cb 2×128×1×256×256 float16 · dA_cumsum 2×64×128×256 float32 · dt 2×64×128×256 float16 · prev_states 2×128×64×64×128 float32 · x 2×32768×64×64 float16 · y 2×32768×64×64 float32 | 0.0001474 | opentile_ascend | 2699.951 | 13.450% | -66.550 |

## 提交者的分析与经验

### 优化原理

以 OpenTileIR 迁移版 tri 为起点。stream 把衰减乘到 C 上，用矩阵乘累加历史状态与块内贡献，并提前写出前 128 行。row 只调整历史状态 PREV 的读取方式，先按原布局连续读取 64 × 128 的 FP32 块，转换为输入类型后片上转置，避免从全局内存按列取数。外部输入、输出及计时范围不变。

### 实测结果

同卡依次测试三版，四例平均 MFU 从 5.281% 提高至 5.730%，再到 **13.932%**。最终版有效 MBU 53.441%。下表为 15 次设备净耗时的中位数，仅 row 参与本轮提交计分。

| 用例 | tri μs | stream μs | row μs | row MFU |
|---|---:|---:|---:|---:|
| mamba2-780m-float16 | 323.472 | 298.696 | 121.472 | 14.013% |
| mamba2-780m-bfloat16 | 326.776 | 299.883 | 121.904 | 13.964% |
| mamba2-2p7b-bfloat16 | 1067.573 | 982.272 | 396.812 | 14.299% |
| mamba2-1p3b-float16 | 6802.267 | 6296.808 | 2699.951 | 13.450% |

首例反汇编显示，stream 两个向量核各循环 64 次搬运 PREV。row 各发出一次连续搬运，逻辑块内这部分指令执行次数从 128 降到 2。四例耗时较 stream 降低 57.12%–59.60%。仅首例核实指令次数，不能据此推算物理流量减少 64 倍。

### 局限与回退

当前 row 仅验证清单中四例，未达 MFU 80%。保留 [原路线 #113](https://github.com/Teeeio/advanced_compiler_agent/tree/7ac732d3bcc1ff0b3f339b398aef02dc0a23e81d/operators/SSDChunkScanFwdOp/submission) 供追溯，原登记人为 duanyingjun。同卡复测旧仓融合版平均 MFU 为 27.722%，仍快于 row。旧路线的成绩及豁免不用于本轮判定。只完成 NPU 开发自检，未获同输入 GPU 参考。

四例每个 FP32 输出字节对应 128 FLOP。若输出全部在计时内写回 HBM，仅写输出达到 MFU 80% 就需 2.36544 TB/s，高于登记的 1.6 TB/s。缓存和延迟写回可能改变估算，不能仅据此认定不可达。

### 下一步

测量向量准备、L1 搬运和矩阵乘的耗时，验证跨块双缓冲是否减少同步等待。对照实际 HBM 流量和输出写回时点复核分类，确认前仍按 MFU 80% 判断。

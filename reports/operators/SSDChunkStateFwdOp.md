# SSDChunkStateFwdOp

[项目进度](../README.md) · [提交材料 d09ef778](https://github.com/Teeeio/advanced_compiler_agent/tree/d09ef778cd75391f270f0cf66d46984e76c8b026/operators/SSDChunkStateFwdOp/submission) · 2026-12-31

[![SSDChunkStateFwdOp · MBU 与用例覆盖](../versions/SSDChunkStateFwdOp/d09ef778cd75391f270f0cf66d46984e76c8b026.svg)](../versions/SSDChunkStateFwdOp/d09ef778cd75391f270f0cf66d46984e76c8b026.svg)

**自动摘录**　本轮　将权重、序列掩码和布局变换融合到向量侧，按头对复用 B，双缓冲重叠输入搬运、矩阵乘法和 FP32 输出 · 下一步　固定头数与数据类型，对照有无 seq_idx 的搬运和掩码耗时，核对 96 头边界和未对齐输入

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 liqianrui · AscendNPU-IR

**本轮验证**　共 6 例，正确性通过 6 例。

**平均 MBU 150.145%**，相对 90% 目标的余量为 60.145 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 6 例中，6 例的 MBU 达到 90%。最低的两例依次为 `mamba2-1p3b-float16-float32`（101.889%）、`mamba2-780m-seq-idx-float16-float32`（154.422%）。

**下一步**　固定头数与数据类型，对照有无 seq_idx 的搬运和掩码耗时，核对 96 头边界和未对齐输入。

**提交说明**　将权重、序列掩码和布局变换融合到向量侧，按头对复用 B，双缓冲重叠输入搬运、矩阵乘法和 FP32 输出。非专用形状沿用原路径。6/6 例通过全部输出及输入保护检查。等权平均 MBU 150.145%，其中 6 例达到 90%。

[本路线历史最佳 150.145%](https://github.com/Teeeio/advanced_compiler_agent/commit/d09ef778cd75391f270f0cf66d46984e76c8b026)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 6/6 · MBU 150.145%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-float16-float32` | Bmat 2×32768×1×128 float16 · dA_cumsum 2×64×128×256 float32 · dt 2×64×128×256 float32 · seq_idx 2×32768 int32 · states 2×128×64×64×128 float32 · x 2×32768×64×64 float16 | 5.149e-06 | tileops | 689.681 | 101.889% | +11.889 |
| `mamba2-2p7b-bfloat16-float32` | Bmat 4×2048×1×128 bfloat16 · dA_cumsum 4×80×8×256 float32 · dt 4×80×8×256 float32 · states 4×8×80×64×128 float32 · x 4×2048×80×64 bfloat16 | 3.975e-05 | tileops | 61.823 | 177.030% | +87.030 |
| `mamba2-780m-bfloat16-float32` | Bmat 1×4096×1×128 bfloat16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 bfloat16 | 3.278e-05 | tileops | 21.299 | 155.388% | +65.388 |
| `mamba2-780m-float16-float32` | Bmat 1×4096×1×128 float16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 float16 | 4.767e-06 | tileops | 21.076 | 157.032% | +67.032 |
| `mamba2-780m-seq-idx-bfloat16-float32` | Bmat 1×4096×1×128 bfloat16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · seq_idx 1×4096 int32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 bfloat16 | 4.297e-05 | tileops | 21.344 | 155.106% | +65.106 |
| `mamba2-780m-seq-idx-float16-float32` | Bmat 1×4096×1×128 float16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · seq_idx 1×4096 int32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 float16 | 5.908e-06 | tileops | 21.439 | 154.422% | +64.422 |

## 提交者的分析与经验

### SSDChunkStateFwdOp · AscendNPU-IR

### 优化原理

将权重、序列掩码和布局变换融合到向量侧，按头对复用 B，双缓冲重叠输入搬运、矩阵乘法和 FP32 输出。非专用形状沿用原路径。 旧包采用图事件时延。新结果重新采集 FFTS 设备执行区间并集，保留有无 seq_idx 两类形状。

### 实测结果

6/6 例通过全部输出及输入保护检查。等权平均 MBU 150.145%，其中 6 例达到 90%。最低为 mamba2-1p3b-float16-float32（101.889%），最高为 mamba2-2p7b-bfloat16-float32（177.030%）。

| case_id | 平均 μs | MFU | 有效 MBU | 最大绝对误差 |
|---|---:|---:|---:|---:|
| mamba2-780m-float16-float32 | 21.076 | 40.551% | 157.032% | 4.766508936882019e-06 |
| mamba2-780m-bfloat16-float32 | 21.299 | 40.127% | 155.388% | 3.278162330389023e-05 |
| mamba2-2p7b-bfloat16-float32 | 61.823 | 46.081% | 177.030% | 3.974791616201401e-05 |
| mamba2-780m-seq-idx-float16-float32 | 21.439 | 39.865% | 154.422% | 5.908310413360596e-06 |
| mamba2-780m-seq-idx-bfloat16-float32 | 21.344 | 40.042% | 155.106% | 4.296749830245972e-05 |
| mamba2-1p3b-float16-float32 | 689.681 | 26.436% | 101.889% | 5.149282515048981e-06 |

按官方用例和种子对照 PyTorch NPU 参考。预热 3 次，每次调用前在计时窗口外冲刷 1 GiB，保留 15 次 FFTS 设备区间并集。各例用算术平均时延计算双指标，再对用例等权平均。固定分母为 378.4704 TFLOP/s 与 1.6 TB/s。有效 MBU 使用逻辑字节，包含可能由缓存承担的访问。

### 局限与回退

为多个头复用 B 会增加片上数据驻留。按逻辑字节计得的有效带宽包含缓存服务的访问，不能反推实际 HBM 流量。 平台默认频率，未执行锁频和同输入 GPU 对照。本轮为 S4 开发候选，正式验收另行复测。 表中保留全部低于目标的输入。旧口径记录仅用于追溯，见[原实现与变更](https://github.com/xiaolv-667/advanced_compiler_agent/pull/24)。

### 下一步

固定头数与数据类型，对照有无 seq_idx 的搬运和掩码耗时，核对 96 头边界和未对齐输入。

# Mamba2FwdOp

[项目进度](../README.md) · [提交材料 21cb2703](https://github.com/Teeeio/advanced_compiler_agent/tree/21cb2703678c20546f45940eaae22a2b50cf9e24/operators/Mamba2FwdOp/submission) · 2026-12-31

[![Mamba2FwdOp · MBU 与用例覆盖](../versions/Mamba2FwdOp/21cb2703678c20546f45940eaae22a2b50cf9e24.svg)](../versions/Mamba2FwdOp/21cb2703678c20546f45940eaae22a2b50cf9e24.svg)

**自动摘录**　本轮　真实Python3.12.9和TileLang0.1.15环境下复测BT128基线，8/8双输出通过… · 下一步　保持原始样本与源码指纹，稳定预约窗口对照三角扫描和当前基线，继续结构优化；另按统一口径补正式验收

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 wangsicheng · OpenTileIR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 17.374%**，距 90% 目标还差 72.626 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `mamba2-1p3b-float16`（16.063%）、`mamba2-1p3b-dt-bias-float16`（16.338%）。

**下一步**　保持原始样本与源码指纹，稳定预约窗口对照三角扫描和当前基线，继续结构优化；另按统一口径补正式验收。

**提交说明**　真实Python3.12.9和TileLang0.1.15环境下复测BT128基线，8/8双输出通过，每例3次预热15个官方清缓存设备区间并集样本，等权MBU 17.3741%，未达90%。共享未锁频开发数据，不是正式验收。

[本路线历史最佳 17.374%](https://github.com/Teeeio/advanced_compiler_agent/commit/21cb2703678c20546f45940eaae22a2b50cf9e24)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MBU 17.374%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-dt-bias-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0001762 | opentile_ascend | 802.242 | 16.338% | -73.662 |
| `mamba2-1p3b-dt-bias-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0002871 | opentile_ascend | 808.418 | 16.376% | -73.624 |
| `mamba2-1p3b-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.000168 | opentile_ascend | 815.980 | 16.063% | -73.937 |
| `mamba2-1p3b-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0001377 | opentile_ascend | 800.661 | 16.534% | -73.466 |
| `mamba2-2p7b-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001091 | opentile_ascend | 232.577 | 18.069% | -71.931 |
| `mamba2-2p7b-dt-bias-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.002194 | opentile_ascend | 232.842 | 18.049% | -71.951 |
| `mamba2-2p7b-dt-bias-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001013 | opentile_ascend | 232.091 | 18.813% | -71.187 |
| `mamba2-2p7b-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001228 | opentile_ascend | 232.868 | 18.750% | -71.250 |

## 提交者的分析与经验

### Mamba2FwdOp OpenTileIR 环境修复与复测

### 优化原理

保留合并访存的dt预处理、BT128加权输入、K128/N64块状态、W2048状态传递和BM256/BK128扫描。本轮只修环境并复测，五个计分kernel/helper字节与原始实现一致，没有新增结构优化。三角扫描仍是历史正确性备选，不计入当前成绩。

### 实测结果

2026-12-31物理卡4、逻辑卡0，8/8用例的y和final_states通过冻结参考与容差检查。每例3次预热、15次设备执行区间并集，120个样本全部保留。Python3.12.9、torch2.13.0+cpu、torch_npu2.13.0.rc1、TileLang0.1.15、CANN组件9.2.0、驱动26.2.rc1。官方TileLang的1GiB清缓存核已独立确认标记，清缓存位于计时窗口外。等权MBU 17.37412096%，未达90%。

| case_id | 均值微秒 | 开发MBU |
|---|---:|---:|
| mamba2-1p3b-dt-bias-float16 | 802.242 | 16.3382% |
| mamba2-1p3b-dt-bias-init-float16 | 808.418 | 16.3756% |
| mamba2-1p3b-float16 | 815.980 | 16.0632% |
| mamba2-1p3b-init-float16 | 800.661 | 16.5342% |
| mamba2-2p7b-bfloat16 | 232.577 | 18.0693% |
| mamba2-2p7b-dt-bias-bfloat16 | 232.842 | 18.0489% |
| mamba2-2p7b-dt-bias-init-bfloat16 | 232.091 | 18.8132% |
| mamba2-2p7b-init-bfloat16 | 232.868 | 18.7504% |

全部样本在results.jsonl，指纹和本轮证据在candidate/retest_20261231.json。昨天8.7976%及其旧环境单列candidate/history_20261230.json，不混入本轮。环境、清缓存和窗口均变化，不能将两轮差异宣称为代码提速，不能推断其他进程的因果影响。

### 局限与回退

共享未锁频；观察到另一Python进程占用约13.4GiB显存，当前容器不能查看其脚本。不是正式验收。共享B v1数值失败、v2生产者变慢、v3均值回退的负结果保留在candidate/experiments.json。三角扫描历史8/8正确但没有新性能结果。原AscendNPU-IR成绩和最新上游实现在Git历史中保留，不混用。卡0新旧Python都在最小填充后的同步阻塞，卡2/3设置设备失败；本轮只使用已登记且最小计算通过的卡4，不重置设备。

例如mamba2-2p7b-bfloat16的全部15样本均值见表，没有剔除异常值或选择最快窗口。尚缺正式全量pytest、GPU参考三轮、独占和锁频证据。保持BT128入口，不采用未经性能验证的备选。

### 下一步

稳定登记窗口下对照三角扫描与BT128，减少扫描访存和中间量落盘；保留失败候选与回退。正式验收按团队统一口径另做，不以S3开发合并代替正式达标。

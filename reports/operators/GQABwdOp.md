# GQABwdOp

[项目进度](../README.md) · [提交材料 ee0ca77a](https://github.com/Teeeio/advanced_compiler_agent/tree/ee0ca77a032794b0353d946d3aa7c59caee9fc62/operators/GQABwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 16 例，正确性通过 16 例。

**平均 MBU 32.499%**，距 90% 目标还差 57.501 个百分点。

已测 16 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-70b-long-bfloat16`（16.265%）、`llama-70b-long-float16`（16.270%）。

**当前阻塞**　融合反向已把平均耗时降到约 387 µs，但官方声明字节口径 MBU 仅约 32.5%，短例/多头流水填排与 Delta、清零固定开销仍在；AscendNPU-IR 下无更大杠杆，等待转 OpenTileIR。

**下一步**　保留融合反向候选；转 OpenTileIR 后处理短例流水填排与固定开销，当前 AscendNPU-IR 下不再微调。

**提交说明**　16 例全部正确且已测，平均 MBU 32.499%，未达 90%。单内核五 GEMM 融合、BSHD 直读直写、快速 Delta 与 LSE 缩放并入主内核，平均耗时较起点 5472.9→387.2 µs（约 14.14×）。

[本路线历史最佳 32.499%](https://github.com/Teeeio/advanced_compiler_agent/commit/ee0ca77a032794b0353d946d3aa7c59caee9fc62)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 8/8 · MBU 31.616%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | dk 1×2048×8×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×8×128 bfloat16 · is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 | 0.03125 | tileops | 582.240 | 16.265% | -73.735 |
| `llama-70b-long-float16` | dk 1×2048×8×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×8×128 float16 · is_causal=True · k 1×2048×8×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×8×128 float16 | 0.007812 | tileops | 582.060 | 16.270% | -73.730 |
| `llama-70b-long-mha-bfloat16` | dk 1×2048×64×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×64×128 bfloat16 · is_causal=True · k 1×2048×64×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×64×128 bfloat16 | 0.03125 | tileops | 661.358 | 25.417% | -64.583 |
| `llama-70b-long-mha-float16` | dk 1×2048×64×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×64×128 float16 · is_causal=True · k 1×2048×64×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×64×128 float16 | 0.003906 | tileops | 661.667 | 25.405% | -64.595 |
| `llama-70b-short-bfloat16` | dk 2×512×8×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×8×128 bfloat16 · is_causal=True · k 2×512×8×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×8×128 bfloat16 | 0.0625 | tileops | 136.999 | 34.562% | -55.438 |
| `llama-70b-short-float16` | dk 2×512×8×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×8×128 float16 · is_causal=True · k 2×512×8×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×8×128 float16 | 0.007812 | tileops | 137.419 | 34.457% | -55.543 |
| `llama-70b-short-mha-bfloat16` | dk 2×512×64×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×64×128 bfloat16 · is_causal=True · k 2×512×64×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×64×128 bfloat16 | 0.03125 | tileops | 167.207 | 50.267% | -39.733 |
| `llama-70b-short-mha-float16` | dk 2×512×64×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×64×128 float16 · is_causal=True · k 2×512×64×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×64×128 float16 | 0.003906 | tileops | 167.138 | 50.288% | -39.712 |

### Llama 8B · 性能已测 8/8 · MBU 33.381%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 | 0.03125 | tileops | 588.686 | 17.868% | -72.132 |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 | 0.003906 | tileops | 588.926 | 17.861% | -72.139 |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 | 0.03125 | tileops | 661.563 | 25.409% | -64.591 |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 | 0.003906 | tileops | 661.047 | 25.429% | -64.571 |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 | 0.0625 | tileops | 131.505 | 39.993% | -50.007 |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 | 0.007812 | tileops | 132.174 | 39.790% | -50.210 |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 | 0.03125 | tileops | 166.966 | 50.340% | -39.660 |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 | 0.003906 | tileops | 166.893 | 50.361% | -39.639 |

## 提交者的分析与经验

### 优化原理

GQA 反向原来是预处理、主反向与 LSE 乘法等多段路径，且布局转换产生大量额外内核。候选新增 `gqa_bwd_fused.py`，对因果、D=128、序列长度为 128 倍数的官方形状走单内核五 GEMM 融合：Q/K/V/dO 按 BSHD 跨步直读直写，去掉布局转置；使用精确因果掩码与跨组扁平流水，`T.Stage` 控制流水级数，FixPipe 原子加写回 dQ；设备端快速 Delta 内核按扁平 `(b,h,i,g,s)` 顺序直接由 O 和 dO 计算行点积并写回，替代原来的两 GEMM 前处理；LSE 的 ln2 缩放并入主内核算 P/dS 打包阶段，去掉独立 LSE 乘法核与中间张量。`gqa_bwd.py` 只在满足条件的官方对齐形状分派融合路径，其余形状保留原预处理与反向实现。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 16 个官方用例：16/16 正确性通过，3 个输出均完整检查。16 例等权平均 MBU 为 **32.499%**，平均逐例耗时 387.12 µs，未达 90% 目标。

代表性结果：`llama-70b-long-bfloat16` 582.24 µs / MBU 16.26%，`llama-8b-short-float16` 132.17 µs / MBU 39.79%，`llama-70b-long-mha-bfloat16` 661.36 µs / MBU 25.42%，`llama-8b-long-float16` 588.93 µs / MBU 17.86%。优化演进中平均耗时由基线 5472.9 µs 降到 387.2 µs（约 14.14×）；长例延迟约 582～662 µs、短例约 131～168 µs。

### 局限与回退

融合反向已经把大部分前处理和布局开销消掉，但短序列和多头用例仍有每块流水填排约 3～4 µs 的固定开销，快速 Delta 内核约 24～45 µs、dQ 清零约 7～11 µs，均接近小工作集的固定开销/HBM 地板。按官方声明字节口径，该大计算量反向的 MBU 均值约 32.5%，距 90% 仍有明显差距；此前 K/V L2 非分配提示、kv-major 块序、Delta 2D 分块、流水级数 2/4 等尝试均无收益或变慢。计时未锁频，宿主机独占情况未核实；其它形状可回退到 `gqa_bwd.py` 原实现。

### 下一步

保留融合反向候选，不继续做小参数微调；转 OpenTileIR 后重点检查能否降低短例每块流水填排与 Delta/清零固定开销，或在官方口径下重新设计反向数据流。

# GLAChunkBwdOp

[项目进度](../README.md) · [提交材料 78d8a943](https://github.com/Teeeio/advanced_compiler_agent/tree/78d8a9434eb3117be8675900ec843cb3ce8e9e1f/operators/GLAChunkBwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 7.478%**，距 90% 目标还差 82.522 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `train-2k-bfloat16`（5.819%）、`train-2k-float16`（5.874%）。

**当前阻塞**　跨 chunk 状态梯度串行链、小矩阵乘效率低与中间流量大，AscendNPU-IR 下多轮 BMM/尾块/扫描原语尝试无收益，平均 MBU 仅约 7.5%；需转 OpenTileIR 或新算法。

**下一步**　等待转 OpenTileIR，从减少串行状态梯度链与中间张量流量入手重构；当前版本保留为回退基线。

**提交说明**　8 例全部正确且已测，平均 MBU 7.478%，未达 90%。门控与反向尾处理已融合为向量内核，但跨 chunk 串行递推、小矩阵乘与中间流量限制明显；提交当前进度与卡点。

[本路线历史最佳 7.478%](https://github.com/Teeeio/advanced_compiler_agent/commit/78d8a9434eb3117be8675900ec843cb3ce8e9e1f)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 8/8 · MBU 7.478%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 bfloat16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 bfloat16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | 6.985e-09 | tileops | 1853.799 | 8.493% | -81.507 |
| `train-16k-float16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 float16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 float16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | 1.444e-08 | tileops | 1854.973 | 8.488% | -81.512 |
| `train-2k-bfloat16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 bfloat16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 bfloat16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | 5.297e-09 | tileops | 340.663 | 5.819% | -84.181 |
| `train-2k-float16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 float16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 float16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | 5.355e-09 | tileops | 337.505 | 5.874% | -84.126 |
| `train-4k-bfloat16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 bfloat16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 bfloat16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | 4.54e-09 | tileops | 539.339 | 7.321% | -82.679 |
| `train-4k-float16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 float16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 float16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | 1.071e-08 | tileops | 539.988 | 7.312% | -82.688 |
| `train-8k-bfloat16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 bfloat16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 bfloat16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | 4.889e-09 | tileops | 953.698 | 8.263% | -81.737 |
| `train-8k-float16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 float16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 float16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | 9.779e-09 | tileops | 955.132 | 8.251% | -81.749 |

## 提交者的分析与经验

### 优化原理

GLA 反向的核心是跨 chunk 的状态梯度递推与较长的元素链。现有实现把状态梯度递推做成单个扫描内核，并逐步把门控操作数构造、反向尾处理合并为向量内核：状态梯度在 chunk 间串行扫描，chunk 内的矩阵乘和元素操作按依赖顺序组织；`dim_k` 非 tile 倍数时保留 torch 尾部回退；使用 `get_num_vector_cores()` 按实际向量核数发射网格，避免固定 64 块产生尾波。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 8 个官方用例：8/8 正确性通过，4 个输出均完整检查。8 例等权平均 MBU 为 **7.478%**，平均逐例耗时 921.89 µs，远未达到 90% 目标。

代表性结果：`train-16k-bfloat16` 1853.80 µs / MBU 8.49%，`train-2k-bfloat16` 340.66 µs / MBU 5.82%，`train-8k-bfloat16` 953.70 µs / MBU 8.26%。此前第二步门控/尾处理融合把 MBU 推进到约 7.4%；第三步把尾处理并入主内核的单 kernel 方案虽然 8/8 正确，但平均耗时 930.3→1200.1 µs（+29%），已回退。

### 局限与回退

性能受三类结构瓶颈限制：跨 chunk 状态梯度递推是串行依赖链，chunk 内矩阵乘规模小、利用率低，且中间张量多导致额外读写流量。第三步单内核融合因每线程 192 次串行依赖和 shared 转储开销明显变慢（16k +596 µs），寄存器化 microbenchmark 仅快 17.6%，不足以转正；BMM/尾块/扫描原语等其它尝试也无收益。计时未锁频，宿主机独占情况未核实；回退版本保留在基线 `gla_chunk.py`，第三步失败实现未合入。

### 下一步

保留当前 AscendNPU-IR 实现作为进度快照，不再在该工具链上继续小优化；转 OpenTileIR 后需要从算法/数据流重构（减少串行链和中间流量）重新冲目标。

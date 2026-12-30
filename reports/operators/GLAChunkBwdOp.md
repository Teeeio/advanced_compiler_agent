# GLAChunkBwdOp

[项目进度](../README.md) · [提交材料 a35420f2](https://github.com/Teeeio/advanced_compiler_agent/tree/a35420f2af3c64a73137062568fa723a7cd19b76/operators/GLAChunkBwdOp/submission) · 2026-12-29

[![GLAChunkBwdOp · MBU 与用例覆盖](../versions/GLAChunkBwdOp/a35420f2af3c64a73137062568fa723a7cd19b76.svg)](../versions/GLAChunkBwdOp/a35420f2af3c64a73137062568fa723a7cd19b76.svg)

**自动摘录**　本轮　门控指数用倒数复用、反向后缀改前向扫描、状态工作区与安全矩阵乘改用输入精度、融合 dV 消除一遍重复读取 · 瓶颈　跨块状态递推仍只按 batch×head 并行，剩余约四成耗时

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 20.912%**，距 90% 目标还差 69.088 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `train-2k-bfloat16`（20.194%）、`train-2k-float16`（20.302%）。

**当前阻塞**　跨块状态递推仍只按 batch×head 并行，剩余约四成耗时；安全矩阵乘与状态工作区降为输入精度后门控大矩阵乘仍占主要计算，平均 MBU 20.91% 低于 90%；其他 chunk_size 未验证。

**下一步**　继续压缩跨块状态递推（约四成耗时）并评估两段流水或分组扫描的实用方案；以 train-16k-bfloat16 低于 0.76 毫秒且 8 例误差仍通过为保留门槛。

**提交说明**　OpenTileIR 路线优化：前向状态/反向 dh 串行携带内核与单块并行梯度内核；门控指数用倒数复用、反向后缀改前向扫描、状态工作区与安全矩阵乘改用输入精度、融合 dV 消除一遍重复读取。8 例全部验证通过，平均 MBU 20.91%，未达 90%。

[本路线历史最佳 20.912%](https://github.com/Teeeio/advanced_compiler_agent/commit/a35420f2af3c64a73137062568fa723a7cd19b76)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MBU 20.912%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 bfloat16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 bfloat16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | 6.928e-05 | opentile | 761.299 | 20.682% | -69.318 |
| `train-16k-float16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 float16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 float16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | 7.007e-05 | opentile | 755.235 | 20.848% | -69.152 |
| `train-2k-bfloat16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 bfloat16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 bfloat16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | 5.967e-05 | opentile | 98.171 | 20.194% | -69.806 |
| `train-2k-float16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 float16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 float16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | 6.042e-05 | opentile | 97.651 | 20.302% | -69.698 |
| `train-4k-bfloat16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 bfloat16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 bfloat16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | 6.29e-05 | opentile | 184.656 | 21.383% | -68.617 |
| `train-4k-float16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 float16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 float16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | 6.28e-05 | opentile | 182.441 | 21.643% | -68.357 |
| `train-8k-bfloat16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 bfloat16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 bfloat16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | 8.05e-05 | opentile | 373.683 | 21.089% | -68.911 |
| `train-8k-float16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 float16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 float16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | 5.616e-05 | opentile | 372.532 | 21.154% | -68.846 |

## 提交者的分析与经验

### GLAChunkBwdOp · OpenTileIR 经验

### 优化原理

GLA 反向由跨块状态递推和块内梯度两部分组成。OpenTileIR 实现把状态前向扫描与状态梯度反向扫描合并到同一内核的两个分支，使 `2×B×H` 个程序并发；`dQ/dK/dG/dV` 合并到一个按 `(b,h,chunk)` 并行的内核，所有加载使用显式标量行步长实现二维整块搬运。

本轮优化要点：

1. 门控指数复用：只算 `E=exp(gc)`、`El=exp(gl)`，`exp(-gc)=1/E`、`exp(gl-gc)=El/E`，去掉两遍矩阵指数。
2. `dg` 反向后缀累积转为 `总和 - 前向包含前缀 + 当前行`，把昂贵的反向 `tl.cumsum` 换成前向扫描加一次求和。
3. 状态工作区 `hws/dhws` 改用输入 dtype，写入/读取流量减半；状态扫描中的 dot 与 `dV` 非门控 dot 改用输入 dtype。门控缩放矩阵乘保留 fp32 累加，操作数转 bf16，实测同时保证精度与吞吐。
4. 把 `dV` 的两次矩阵乘并入梯度内核，省去 `q/k/g/v/do` 与 `dh` 的整遍重复读取和一次内核启动。

### 实测结果

官方 Verify 8/8 通过（最大绝对误差约 8e-5，每个输出均低于幅值 1% 的容差，最坏一处约用掉 75% 容差）。15 样本、3 预热、1 GiB 刷洗的官方口径：8 例等权平均 MBU 20.91%，平均耗时 353.2 微秒；`train-16k-bfloat16` 从约 1.64 毫秒降到 761.3 微秒，`train-2k-bfloat16` 从约 0.21 毫秒降到 98.2 微秒。相比本轮前 9.67% MBU、762.8 微秒提升约 2.16 倍。

### 局限与回退

- 跨块状态递推仍只按 `(b,h)` 并行，约剩四成耗时；此前分组两级扫描前缀核过慢（1.46 毫秒）已回退，本轮未再采用。
- 按 V 列拆分状态扫描在 2k/16k 都显著变慢（32 列时 129/1001 微秒），已回退；循环 `num_stages`、`exp2` 替换也无收益。
- 单独把某一条门控点乘改为 bf16 时出现编译器混合精度结果错乱，只有成组改精度才通过，继续使用需全量复验。
- 仅针对 `chunk_size=64, D=64` 的官方配置验证；其他块大小及非零初始状态未在官方用例之外核验。

### 下一步

继续压缩跨块状态递推（约四成耗时），优先寻找不增加状态工作区流量的两段扫描或流水方案；以 16k bf16 低于 0.76 毫秒且 8 例误差仍通过为保留门槛。

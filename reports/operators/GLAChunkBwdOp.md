# GLAChunkBwdOp

[项目进度](../README.md) · [提交材料 aeb6d797](https://github.com/Teeeio/advanced_compiler_agent/tree/aeb6d797a80c1526ecc03dee2a395c7334051668/operators/GLAChunkBwdOp/submission) · 2026-12-29

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 9.674%**，距 90% 目标还差 80.326 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `train-2k-bfloat16`（9.431%）、`train-2k-float16`（9.436%）。

**当前阻塞**　跨块状态递推只按 batch×head 并行，小矩阵乘与中间状态写回占大头；分组两级扫描因前缀核约 1.46 毫秒变慢已回退；其他 chunk_size 未验证。

**下一步**　优先把跨块状态递推的前缀计算融合进局部扫描或梯度核降低 16k 延迟，并以 train-16k-bfloat16 低于 1.64 毫秒作为保留门槛。

**提交说明**　OpenTileIR 路线实现：前向状态与反向状态梯度按 head 并发合并内核，dQ/dK/dG 与 dV 分块并行，显式行步长整块搬运。8 例全部验证通过，平均 MBU 9.67%，未达 90%；分组两级扫描因前缀核开销过大已回退。

[本路线历史最佳 9.674%](https://github.com/Teeeio/advanced_compiler_agent/commit/aeb6d797a80c1526ecc03dee2a395c7334051668)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 8/8 · MBU 9.674%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 bfloat16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 bfloat16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | 1.164e-08 | opentile | 1639.673 | 9.603% | -80.397 |
| `train-16k-float16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 float16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 float16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | 2.282e-08 | opentile | 1632.925 | 9.642% | -80.358 |
| `train-2k-bfloat16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 bfloat16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 bfloat16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | 5.588e-09 | opentile | 210.211 | 9.431% | -80.569 |
| `train-2k-float16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 float16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 float16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | 2.747e-08 | opentile | 210.087 | 9.436% | -80.564 |
| `train-4k-bfloat16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 bfloat16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 bfloat16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | 5.821e-09 | opentile | 402.070 | 9.821% | -80.179 |
| `train-4k-float16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 float16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 float16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | 1.49e-08 | opentile | 401.744 | 9.829% | -80.171 |
| `train-8k-bfloat16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 bfloat16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 bfloat16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | 7.451e-09 | opentile | 802.638 | 9.819% | -80.181 |
| `train-8k-float16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 float16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 float16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | 1.444e-08 | opentile | 803.145 | 9.812% | -80.188 |

## 提交者的分析与经验

### GLAChunkBwdOp · OpenTileIR 经验

### 优化原理

GLA 反向由跨块状态递推和块内梯度两部分组成。OpenTileIR 实现中，状态前向扫描与状态梯度反向扫描合并到同一内核的两个分支，使 `2×B×H` 个程序并发占用核；dQ/dK/dG 与 dV 分成块并行内核，所有加载使用显式标量行步长，保证每块一次二维搬运。块内门控累积用 64 宽 `tl.cumsum`。

### 实测结果

官方 Verify 8/8 通过（最大绝对误差约 1e-8）。快速 3 样本开发协议 8 例等权平均 MBU 9.67%，平均耗时 762.8 微秒；`train-16k-bfloat16` 约 1.64 毫秒，`train-2k-bfloat16` 约 0.21 毫秒。相比旧 AscendNPU-IR 记录的 7.44% MBU、平均 0.93 毫秒有提升。

### 局限与回退

跨块状态递推只按 `(b,h)` 并行（只有 `2×B×H` 个程序），块内小矩阵乘与中间状态写回仍占大头；分组两级扫描虽然局部状态结果正确，但前缀核开销约 1.46 毫秒使 16k 变慢到 2.93 毫秒，已回退。实现只针对 `chunk_size=64, D=64` 的官方配置验证；`has_initial_state` 为真且 `h` 非零的语义未在官方用例之外核验。

### 下一步

优先把跨块状态递推改为更省同步和访存的两级方案（例如把前缀计算融合进局部扫描或梯度核，降低 16k 的前缀开销），并尝试减少每块重复的 exp/cumsum 结果；以 16k bf16 用例为门禁，只有端到端延迟低于 1.64 毫秒才保留。

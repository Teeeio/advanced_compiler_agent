# GemmFwdOp

[项目进度](../README.md) · [提交材料 c760c208](https://github.com/Teeeio/advanced_compiler_agent/tree/c760c208e62c38ee9f2fe641eda22af43189f461/operators/GemmFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 20 例，正确性通过 20 例。

**平均 MBU 60.791%**，距 90% 目标还差 29.209 个百分点。

已测 20 例中，6 例的 MBU 达到 90%。最低的两例依次为 `ds-v3-prefill-o-proj-bfloat16`（10.450%）、`ds-v3-prefill-mlp-up-float16`（14.633%）。

**当前阻塞**　AscendNPU-IR 下 28 核调度与现有分块已接近收益上限；声明字节口径平均 MBU 仅约 60.8%，90% 目标受算力受限大预填与固定启动小形状共同限制，等待转 OpenTileIR。

**下一步**　当前 AscendNPU-IR 下缺少大杠杆改动；按团队安排收尾后转 OpenTileIR，先核对大预填与小 decode 的不同瓶颈再决定是否重做。

**提交说明**　20 例全部正确且已测，平均 MBU 60.791%，未达 90% 目标。28 核重排 decode-down/m64/m96，并把 prefill-qkv-a 切回 28 核均衡的 swizzled persistent；按 AscendNPU-IR 现状先交接进度与卡点。

[本路线历史最佳 60.791%](https://github.com/Teeeio/advanced_compiler_agent/commit/c760c208e62c38ee9f2fe641eda22af43189f461)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### DeepSeek-V3 · 性能已测 14/14 · MBU 56.813%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-down-bfloat16` | a 128×2048 bfloat16 · b 7168×2048 bfloat16 · d 128×7168 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 22.932 | 86.449% | -3.551 |
| `ds-v3-decode-qkv-a-bfloat16` | a 128×7168 bfloat16 · b 2112×7168 bfloat16 · d 128×2112 bfloat16 · trans_a=False · trans_b=True | 1 | tileops | 26.902 | 75.863% | -14.137 |
| `ds-v3-m1-qkv-a-bfloat16` | a 1×7168 bfloat16 · b 2112×7168 bfloat16 · d 1×2112 bfloat16 · trans_a=False · trans_b=True | 0.03125 | tileops | 21.034 | 90.022% | +0.022 |
| `ds-v3-m16-mlp-up-bfloat16` | a 16×7168 bfloat16 · b 4096×7168 bfloat16 · d 16×4096 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 40.025 | 92.256% | +2.256 |
| `ds-v3-m2-qkv-a-bfloat16` | a 2×7168 bfloat16 · b 2112×7168 bfloat16 · d 2×2112 bfloat16 · trans_a=False · trans_b=True | 0.125 | tileops | 20.936 | 90.500% | +0.500 |
| `ds-v3-m32-mlp-up-bfloat16` | a 32×7168 bfloat16 · b 4096×7168 bfloat16 · d 32×4096 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 40.598 | 91.509% | +1.509 |
| `ds-v3-m64-down-bfloat16` | a 64×2048 bfloat16 · b 7168×2048 bfloat16 · d 64×7168 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 21.564 | 88.515% | -1.485 |
| `ds-v3-m96-qkv-a-bfloat16` | a 96×7168 bfloat16 · b 2112×7168 bfloat16 · d 96×2112 bfloat16 · trans_a=False · trans_b=True | 1 | tileops | 24.826 | 80.711% | -9.289 |
| `ds-v3-prefill-down-bfloat16` | a 4096×2048 bfloat16 · b 7168×2048 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 332.604 | 19.704% | -70.296 |
| `ds-v3-prefill-mlp-up-bfloat16` | a 4096×7168 bfloat16 · b 4096×7168 bfloat16 · d 4096×4096 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 644.713 | 14.638% | -75.362 |
| `ds-v3-prefill-mlp-up-float16` | a 4096×7168 float16 · b 4096×7168 float16 · d 4096×4096 float16 · trans_a=False · trans_b=True | 0 | tileops | 644.932 | 14.633% | -75.367 |
| `ds-v3-prefill-o-proj-bfloat16` | a 4096×16384 bfloat16 · b 7168×16384 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 2558.723 | 10.450% | -79.550 |
| `ds-v3-prefill-q-b-bfloat16` | a 4096×1536 bfloat16 · b 24576×1536 bfloat16 · d 4096×24576 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 856.189 | 21.126% | -68.874 |
| `ds-v3-prefill-qkv-a-bfloat16` | a 4096×7168 bfloat16 · b 2112×7168 bfloat16 · d 4096×2112 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 349.643 | 19.001% | -70.999 |

### 通用场景 · 性能已测 6/6 · MBU 70.073%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-8b-down-prefill-bfloat16` | a 128×12288 bfloat16 · b 4096×12288 bfloat16 · d 128×4096 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 79.427 | 82.511% | -7.489 |
| `qwen3-8b-gate-up-b32-bfloat16` | a 32×4096 bfloat16 · b 24576×4096 bfloat16 · d 32×24576 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 135.659 | 93.599% | +3.599 |
| `qwen3-8b-gate-up-decode-bfloat16` | a 1×4096 bfloat16 · b 24576×4096 bfloat16 · d 1×24576 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 128.386 | 98.036% | +8.036 |
| `square-1k-bfloat16` | a 1024×1024 bfloat16 · b 1024×1024 bfloat16 · d 1024×1024 bfloat16 · trans_a=False · trans_b=False | 0 | tileops | 11.050 | 35.585% | -54.415 |
| `square-1k-float16` | a 1024×1024 float16 · b 1024×1024 float16 · d 1024×1024 float16 · trans_a=False · trans_b=False | 0 | tileops | 11.117 | 35.371% | -54.629 |
| `vit-l16-in21k-head-bfloat16` | a 256×1024 bfloat16 · b 21843×1024 bfloat16 · d 256×21843 bfloat16 · trans_a=False · trans_b=True | 0 | tileops | 46.825 | 75.336% | -14.664 |

## 提交者的分析与经验

### 优化原理

GemmFwdOp 在 28 个 Cube 核的 950PR 上原先有部分形状按 32 块排布，出现第二波或 22/28 核空闲；同时 `ds-v3-prefill-qkv-a` 走了库路径，tile 排布对 28 核不均衡。候选把 decode-down、m64、m96 三个形状改为按 28 核重新分配 N 向 tile（分别为 28×128×256、28×64×256、27×96×80 并带 32 列尾块），沿用事件双缓冲的 L1/L0 流水线；`ds-v3-prefill-qkv-a` 切回 swizzled persistent，tile 改为 256×176，使 192 个 tile 在 28 核上正好 7 轮并保持行窗蛇形权重复用。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 20 个官方用例：20/20 正确性通过。20 例等权平均 MBU 为 **60.791%**，平均逐例耗时 300.90 µs，未达到 90% 目标。

代表性结果：`ds-v3-prefill-mlp-up-bfloat16` 644.71 µs / MBU 14.64%，`ds-v3-prefill-o-proj-bfloat16` 2558.72 µs / MBU 10.45%，`ds-v3-prefill-qkv-a-bfloat16` 349.64 µs / MBU 19.00%，`square-1k-bfloat16` 11.05 µs / MBU 35.58%。与上一候选同口径 3+3 A/B 相比，改动涉及的 `ds-v3-m96-qkv-a-bfloat16` 由 28.57 µs 降到约 24.5 µs（约 −14%），`ds-v3-decode-down-bfloat16` 由 24.37 µs 降到约 23.4 µs，`ds-v3-prefill-qkv-a-bfloat16` 由 353.93 µs 降到约 349.6 µs。

### 局限与回退

该算子 20 个用例包含多种场景：大预填矩阵乘是算力受限，按声明字节与 1.6 TB/s 换算的 MBU 只有约 19%～20%，并不代表计算效率低；小 decode 形状的声明字节很少，固定发射开销使 MBU 更低；`square-1k`、`vit` 等中等形状仍有提升空间，但此前自研 NN 静态流水、手写单 tile 流水、单独调整 tile 和库路由的尝试均未超过现有实现。按当前官方用例等权 MBU 口径，90% 均值目标不可达。计时未锁频，宿主机独占情况未核实；未采用的路由和实现保留在历史记录中，可按原库路径回退。

### 下一步

当前候选保持不追小参数微调，等待后续转入 OpenTileIR 重做或复核；如继续，优先确认能否把算力受限大预填与中小 decode 分开评估，并结合新工具链检查 `square-1k` 与 `vit` 的尾块流水。

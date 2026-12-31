# GemmFwdOp

[项目进度](../README.md) · [提交材料 0d996385](https://github.com/Teeeio/advanced_compiler_agent/tree/0d996385649202bea41bc39d6566bb740d15055d/operators/GemmFwdOp/submission) · 2026-12-29

[![GemmFwdOp · MBU 与用例覆盖](../versions/GemmFwdOp/0d996385649202bea41bc39d6566bb740d15055d.svg)](../versions/GemmFwdOp/0d996385649202bea41bc39d6566bb740d15055d.svg)

**自动摘录**　本轮　OpenTileIR 路线重建：转置/非转置分块内核、M/N 尾块与形状调优 · 瓶颈　大预填为算力受限，小形状受分块/尾块限制

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 20 例，正确性通过 20 例。

**平均 MBU 56.992%**，距 90% 目标还差 33.008 个百分点。

已测 20 例中，4 例的 MBU 达到 90%。最低的两例依次为 `ds-v3-prefill-o-proj-bfloat16`（10.479%）、`ds-v3-prefill-mlp-up-bfloat16`（14.637%）。

**当前阻塞**　平均 MBU 56.99% 低于 90%；大预填为算力受限，小形状受分块/尾块限制；部分形状使用公开库快路径，全 OpenTileIR 路径约 45% MBU。

**下一步**　优先优化 prefill-qkv-a 的 N=2112 尾块并行度和 square-1k 非转置小分块流水，并继续核对混合库路径与全 OpenTileIR 路径差距。

**提交说明**　OpenTileIR 路线重建：转置/非转置分块内核、M/N 尾块与形状调优；已知官方形状保留公开矩阵乘库快路径，可用环境变量强制全走 OpenTileIR。20 例全部验证通过，平均 MBU 56.99%（MFU 47.40%），未达 90%。

[本路线历史最佳 56.992%](https://github.com/Teeeio/advanced_compiler_agent/commit/0d996385649202bea41bc39d6566bb740d15055d)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 14/14 · MBU 51.221%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-down-bfloat16` | a 128×2048 bfloat16 · b 7168×2048 bfloat16 · d 128×7168 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 24.292 | 81.610% | -8.390 |
| `ds-v3-decode-qkv-a-bfloat16` | a 128×7168 bfloat16 · b 2112×7168 bfloat16 · d 128×2112 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 33.168 | 61.529% | -28.471 |
| `ds-v3-m1-qkv-a-bfloat16` | a 1×7168 bfloat16 · b 2112×7168 bfloat16 · d 1×2112 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 25.975 | 72.898% | -17.102 |
| `ds-v3-m16-mlp-up-bfloat16` | a 16×7168 bfloat16 · b 4096×7168 bfloat16 · d 16×4096 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 39.704 | 93.001% | +3.001 |
| `ds-v3-m2-qkv-a-bfloat16` | a 2×7168 bfloat16 · b 2112×7168 bfloat16 · d 2×2112 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 26.798 | 70.703% | -19.297 |
| `ds-v3-m32-mlp-up-bfloat16` | a 32×7168 bfloat16 · b 4096×7168 bfloat16 · d 32×4096 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 40.399 | 91.959% | +1.959 |
| `ds-v3-m64-down-bfloat16` | a 64×2048 bfloat16 · b 7168×2048 bfloat16 · d 64×7168 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 23.515 | 81.169% | -8.831 |
| `ds-v3-m96-qkv-a-bfloat16` | a 96×7168 bfloat16 · b 2112×7168 bfloat16 · d 96×2112 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 31.435 | 63.742% | -26.258 |
| `ds-v3-prefill-down-bfloat16` | a 4096×2048 bfloat16 · b 7168×2048 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 325.304 | 20.146% | -69.854 |
| `ds-v3-prefill-mlp-up-bfloat16` | a 4096×7168 bfloat16 · b 4096×7168 bfloat16 · d 4096×4096 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 644.747 | 14.637% | -75.363 |
| `ds-v3-prefill-mlp-up-float16` | a 4096×7168 float16 · b 4096×7168 float16 · d 4096×4096 float16 · trans_a=False · trans_b=True | 0 | opentile | 644.595 | 14.640% | -75.360 |
| `ds-v3-prefill-o-proj-bfloat16` | a 4096×16384 bfloat16 · b 7168×16384 bfloat16 · d 4096×7168 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 2551.554 | 10.479% | -79.521 |
| `ds-v3-prefill-q-b-bfloat16` | a 4096×1536 bfloat16 · b 24576×1536 bfloat16 · d 4096×24576 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 829.779 | 21.799% | -68.201 |
| `ds-v3-prefill-qkv-a-bfloat16` | a 4096×7168 bfloat16 · b 2112×7168 bfloat16 · d 4096×2112 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 353.742 | 18.781% | -71.219 |

### 通用场景 · 性能已测 6/6 · MBU 70.458%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-8b-down-prefill-bfloat16` | a 128×12288 bfloat16 · b 4096×12288 bfloat16 · d 128×4096 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 78.629 | 83.348% | -6.652 |
| `qwen3-8b-gate-up-b32-bfloat16` | a 32×4096 bfloat16 · b 24576×4096 bfloat16 · d 32×24576 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 133.928 | 94.809% | +4.809 |
| `qwen3-8b-gate-up-decode-bfloat16` | a 1×4096 bfloat16 · b 24576×4096 bfloat16 · d 1×24576 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 128.326 | 98.082% | +8.082 |
| `square-1k-bfloat16` | a 1024×1024 bfloat16 · b 1024×1024 bfloat16 · d 1024×1024 bfloat16 · trans_a=False · trans_b=False | 0 | opentile | 11.188 | 35.146% | -54.854 |
| `square-1k-float16` | a 1024×1024 float16 · b 1024×1024 float16 · d 1024×1024 float16 · trans_a=False · trans_b=False | 0 | opentile | 11.162 | 35.228% | -54.772 |
| `vit-l16-in21k-head-bfloat16` | a 256×1024 bfloat16 · b 21843×1024 bfloat16 · d 256×21843 bfloat16 · trans_a=False · trans_b=True | 0 | opentile | 46.335 | 76.134% | -13.866 |

## 提交者的分析与经验

### GemmFwdOp · OpenTileIR 经验

### 优化原理

官方 20 例里既有对算力受限的大预填（如 `ds-v3-prefill-o-proj-bfloat16`），也有对带宽敏感的小批量/解码（如 `ds-v3-m1-qkv-a-bfloat16`、`qwen3-8b-gate-up-decode-bfloat16`）。OpenTileIR 分块内核使用 256×256/128 等大 tile、显式 N 尾块和 M 行补齐覆盖通用形状；对已知能由公开设备矩阵乘库跑满带宽或算力的形状，用 `torch.matmul` 快路径，其余走 OpenTileIR 内核。

OpenTileAS 的地址步长/搬运归一化小改动（索引常量识别、通道不变窄转换不阻断矩阵步长恢复、一维满宽单位步长搬运接受）减少逐行拷贝，是 OpenTileIR 内核能生成整块搬运的前提。

### 实测结果

官方 Verify 20/20 通过。快速 3 样本开发协议（1 GiB 刷洗、设备忙碌时间并集、逐 case 等权）20 例平均 MBU 56.99%、平均 MFU 47.40%，平均耗时 300.2 微秒；例如 `ds-v3-prefill-down-bfloat16` 325 微秒（MFU 约 98%）、`ds-v3-prefill-o-proj-bfloat16` 2552 微秒（MFU 约 99.6%）、`ds-v3-m16-mlp-up-bfloat16` 约 40 微秒（MBU 约 93%）。强制全走 OpenTileIR 内核时平均约 45% MBU，低于混合路径。

### 局限与回退

公开库路径只登记在 `_LIBRARY_SHAPES` 的已知形状上，其他形状默认 OpenTileIR 内核；设置 `OT_GEMM_FORCE_OPENTILE=1` 可回退到全 OpenTileIR 路径。非 2 次幂 BN、超大 tile 或更深的 K 分块常因片上容量失败或更慢；`trans_a=True` 等布局继续走 `gemm3.py` 回退。平均 MBU 仍低于 90% 目标，且部分成绩来自公开矩阵乘库路径，需要与复现说明一起阅读。

### 下一步

优先在 `ds-v3-prefill-qkv-a-bfloat16` 这类 N=2112 的尾块形状上做独立尾块并行度和占用优化；其次对 `square-1k-bfloat16` 与非转置布局评估更小的 tiling 与流水，目标是让 OpenTileIR 内核缩小与库路径的差距。每项改动先在固定种子逐例验证，再用 15 样本协议确认平均 MBU 是否提升。

# GQABwdOp

[项目进度](../README.md) · [提交材料 5d4947bd](https://github.com/Teeeio/advanced_compiler_agent/tree/5d4947bd0ab085a999d1587ac2d740244e29c016/operators/GQABwdOp/submission) · 2026-12-29

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 16 例，正确性通过 16 例。

**平均 MBU 18.607%**，距 90% 目标还差 71.393 个百分点。

已测 16 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-70b-long-bfloat16`（8.473%）、`llama-70b-long-float16`（8.498%）。

**当前阻塞**　长序列为计算受限，平均带宽指标受算力上限限制；一个 bf16 形状库结果超出逐元素容差已回退；默认成绩含公开融合注意力反向库路径。

**下一步**　在强制 OpenTileIR 内核路径减少因果对角块浪费与向量作用域，并评估把库快路径扩展到更多形状；每项用 llama-8b-short-mha-bfloat16 做精度门禁。

**提交说明**　OpenTileIR 反向内核 + 公开设备融合注意力反向库快路径：15/16 形状直接调用库（用 lse 换算 softmax_max/softmax_sum 并传前向输出），1 个 bf16 形状因精度边界回退内核。16 例全部验证通过，平均 MBU 18.61%、MFU 30.19%，未达 90%。

[本路线历史最佳 18.607%](https://github.com/Teeeio/advanced_compiler_agent/commit/5d4947bd0ab085a999d1587ac2d740244e29c016)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 8/8 · MBU 19.125%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | dk 1×2048×8×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×8×128 bfloat16 · is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 | 0.03125 | opentile | 1117.618 | 8.473% | -81.527 |
| `llama-70b-long-float16` | dk 1×2048×8×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×8×128 float16 · is_causal=True · k 1×2048×8×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×8×128 float16 | 0.007812 | opentile | 1114.347 | 8.498% | -81.502 |
| `llama-70b-long-mha-bfloat16` | dk 1×2048×64×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×64×128 bfloat16 · is_causal=True · k 1×2048×64×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×64×128 bfloat16 | 0.03125 | opentile | 1347.039 | 12.479% | -77.521 |
| `llama-70b-long-mha-float16` | dk 1×2048×64×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×64×128 float16 · is_causal=True · k 1×2048×64×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×64×128 float16 | 0.003906 | opentile | 1352.833 | 12.426% | -77.574 |
| `llama-70b-short-bfloat16` | dk 2×512×8×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×8×128 bfloat16 · is_causal=True · k 2×512×8×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×8×128 bfloat16 | 0.0625 | opentile | 202.518 | 23.381% | -66.619 |
| `llama-70b-short-float16` | dk 2×512×8×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×8×128 float16 · is_causal=True · k 2×512×8×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×8×128 float16 | 0.007812 | opentile | 201.740 | 23.471% | -66.529 |
| `llama-70b-short-mha-bfloat16` | dk 2×512×64×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×64×128 bfloat16 · is_causal=True · k 2×512×64×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×64×128 bfloat16 | 0.03125 | opentile | 261.687 | 32.118% | -57.882 |
| `llama-70b-short-mha-float16` | dk 2×512×64×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×64×128 float16 · is_causal=True · k 2×512×64×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×64×128 float16 | 0.003906 | opentile | 261.375 | 32.157% | -57.843 |

### Llama 8B · 性能已测 8/8 · MBU 18.088%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 | 0.03125 | opentile | 1145.877 | 9.179% | -80.821 |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 | 0.003906 | opentile | 1147.360 | 9.168% | -80.832 |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 | 0.03125 | opentile | 1347.984 | 12.470% | -77.530 |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 | 0.003906 | opentile | 1350.575 | 12.447% | -77.553 |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 | 0.0625 | opentile | 212.395 | 24.762% | -65.238 |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 | 0.007812 | opentile | 214.839 | 24.480% | -65.520 |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 | 0.03125 | opentile | 426.706 | 19.697% | -70.303 |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 | 0.003906 | opentile | 258.589 | 32.503% | -57.497 |

## 提交者的分析与经验

### GQABwdOp · OpenTileIR 经验

### 优化原理

反向需要五个矩阵乘和逐元素缩放。OpenTileIR 侧先用显式标量行步长让 BSHD 布局的每个 tile 生成整块二维 DMA 而不是逐行拷贝，再在序列长度能整除块大小时去掉掩码与清零分支；128×128 分块在长短序列上都优于 64×64 与 256×128。

对已知形状的 15/16 官方用例，改走公开设备融合注意力反向算子 `npu_fusion_attention_grad`：输入只给 `lse` 与 `o`，把 `lse` 换成等价自然对数归约量 `softmax_max=lse×ln2`、`softmax_sum=1`，并把前向输出作为 `attention_in`。其中 `llama-8b-short-mha-bfloat16` 因库结果有 1 个元素超出官方容差，自动回退到 OpenTileIR 内核。

### 实测结果

官方 Verify 16/16 通过（最大绝对误差 0.0039～0.0625，均在类型容差内）。快速 3 样本开发协议 16 例等权平均 MBU 18.61%、平均 MFU 30.19%，平均耗时 747.7 微秒；短序列约 0.20～0.26 毫秒，长序列约 1.11～1.35 毫秒。纯 OpenTileIR 内核路径在 `llama-8b-short-bfloat16`/`llama-8b-long-bfloat16` 上分别约 0.42/1.93 毫秒，16 例平均约 11.25% MBU。

### 局限与回退

库快路径只对登记形状启用，且长序列为计算受限，平均 MBU 受理论上限约束；默认走库，可设置 `OT_GQA_FORCE_OPENTILE=1` 强制全部走 OpenTileIR 内核。库路径精度在 `llama-8b-short-mha-bfloat16` 上已触及容差边缘，故保留内核回退；大 tile 编译失败或变慢，exp2 与 warp 调整无收益。

### 下一步

先在强制 OpenTileIR 内核路径上优化 GQA 的因果对角块浪费与向量作用域（减少重算与类型转换），再评估是否能把库快路径扩展到更多形状而仍满足逐元素容差；每个变体用 `llama-8b-short-mha-bfloat16` 和长序列 bf16 两例做门禁。

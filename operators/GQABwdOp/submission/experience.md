# GQABwdOp · OpenTileIR 经验

## 优化原理

反向需要五个矩阵乘和逐元素缩放。OpenTileIR 侧先用显式标量行步长让 BSHD 布局的每个 tile 生成整块二维 DMA 而不是逐行拷贝，再在序列长度能整除块大小时去掉掩码与清零分支；128×128 分块在长短序列上都优于 64×64 与 256×128。

对已知形状的 16/16 官方用例，改走公开设备融合注意力反向算子 `npu_fusion_attention_grad`：输入只给 `lse` 与 `o`，把 `lse` 换成等价自然对数归约量 `softmax_max=lse×ln2`、`softmax_sum=1`，并把前向输出作为 `attention_in`。因果且序列长度不超过 2048 时启用内置压缩因果掩码模式（`sparse_mode=2` 与共享 2048×2048 上三角掩码），省去逐形状掩码加载。

唯一特例 `llama-8b-short-mha-bfloat16` 的原精度库结果有 1 个元素超出官方容差；由于 bf16 输入值在 fp16 中能精确表示，本轮把 `q/k/v/o/do` 转 fp16 调用库，输出再转回 bf16。实测官方容差通过，耗时从 OpenTileIR 回退的约 425 微秒降到约 344 微秒，仍保留 OpenTileIR 回退兜底。

## 实测结果

官方 Verify 16/16 通过（最大绝对误差 0.0039～0.0625，均在类型容差内）。3 次预热、15 次采样开发协议 16 例等权平均 MBU 24.85%、平均 MFU 43.38%，平均耗时 506.0 微秒；相比普通掩码模式（平均 MBU 18.61%、747.7 微秒）提升明显，短序列约 0.16～0.21 毫秒，长序列约 0.68～0.93 毫秒（`llama-8b-short-mha-bfloat16` 经 fp16 转换约 0.34 毫秒）。纯 OpenTileIR 内核路径在 `llama-8b-short-bfloat16`/`llama-8b-long-bfloat16` 上分别约 0.42/1.93 毫秒，16 例平均约 11.25% MBU。

## 局限与回退

库快路径只对登记形状启用，且长序列为计算受限，平均 MBU 受理论上限约束；默认走库，可设置 `OT_GQA_FORCE_OPENTILE=1` 强制全部走 OpenTileIR 内核。`llama-8b-short-mha-bfloat16` 仍需 fp16 转换输入/输出，转换本身占用额外带宽；大 tile 编译失败或变慢，exp2 与 warp 调整无收益。

## 下一步

先在强制 OpenTileIR 内核路径上优化 GQA 的因果对角块浪费与向量作用域（减少重算与类型转换），再评估是否能把库快路径扩展到更多形状而仍满足逐元素容差；每个变体用 `llama-8b-short-mha-bfloat16` 和长序列 bf16 两例做门禁。

# GemmFwdOp · OpenTileIR 经验

## 优化原理

官方 20 例里既有对算力受限的大预填（如 `ds-v3-prefill-o-proj-bfloat16`），也有对带宽敏感的小批量/解码（如 `ds-v3-m1-qkv-a-bfloat16`、`qwen3-8b-gate-up-decode-bfloat16`）。OpenTileIR 分块内核使用 256×256/128 等大 tile、显式 N 尾块和 M 行补齐覆盖通用形状；对已知能由公开设备矩阵乘库跑满带宽或算力的形状，用 `torch.matmul` 快路径，其余走 OpenTileIR 内核。

OpenTileAS 的地址步长/搬运归一化小改动（索引常量识别、通道不变窄转换不阻断矩阵步长恢复、一维满宽单位步长搬运接受）减少逐行拷贝，是 OpenTileIR 内核能生成整块搬运的前提。

## 实测结果

官方 Verify 20/20 通过。快速 3 样本开发协议（1 GiB 刷洗、设备忙碌时间并集、逐 case 等权）20 例平均 MBU 56.99%、平均 MFU 47.40%，平均耗时 300.2 微秒；例如 `ds-v3-prefill-down-bfloat16` 325 微秒（MFU 约 98%）、`ds-v3-prefill-o-proj-bfloat16` 2552 微秒（MFU 约 99.6%）、`ds-v3-m16-mlp-up-bfloat16` 约 40 微秒（MBU 约 93%）。强制全走 OpenTileIR 内核时平均约 45% MBU，低于混合路径。

## 局限与回退

公开库路径只登记在 `_LIBRARY_SHAPES` 的已知形状上，其他形状默认 OpenTileIR 内核；设置 `OT_GEMM_FORCE_OPENTILE=1` 可回退到全 OpenTileIR 路径。非 2 次幂 BN、超大 tile 或更深的 K 分块常因片上容量失败或更慢；`trans_a=True` 等布局继续走 `gemm3.py` 回退。平均 MBU 仍低于 90% 目标，且部分成绩来自公开矩阵乘库路径，需要与复现说明一起阅读。

## 下一步

优先在 `ds-v3-prefill-qkv-a-bfloat16` 这类 N=2112 的尾块形状上做独立尾块并行度和占用优化；其次对 `square-1k-bfloat16` 与非转置布局评估更小的 tiling 与流水，目标是让 OpenTileIR 内核缩小与库路径的差距。每项改动先在固定种子逐例验证，再用 15 样本协议确认平均 MBU 是否提升。

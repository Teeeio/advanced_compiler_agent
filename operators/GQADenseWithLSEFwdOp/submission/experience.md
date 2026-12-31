# GQADenseWithLSEFwdOp · OpenTileIR 经验

## 优化原理

官方 6 例都是因果 GQA/MHA 前向并同时输出自然对数 LSE。此前 AscendNPU-IR 版本（S1）历史开发口径 MFU 约 49.95%，本轮改为调用公开推理注意力算子 `npu_fused_infer_attention_score`，开启 `softmax_lse_flag=True` 直接得到 LSE（形状 `[B,H,Sq,1]`，squeeze 后即 `[B,H,Sq]`），省掉从 `softmax_max/softmax_sum` 再算 `log` 与加法两个额外核；因果短序列继续使用 `sparse_mode=2` 与共享 2048×2048 上三角掩码。

尝试过训练用 `npu_fusion_attention` 再自行计算 LSE：注意力主核更快一些，但 StridedSlice、Log、Add 三个额外核在长例共约 27 微秒，总耗时反而高于推理算子直接输出 LSE，因此采用推理算子。

## 实测结果

官方 6 例全部验证通过（o 最大绝对误差 fp16 0.00195/bf16 0.0156，LSE 约 1e-6）。3 预热、15 样本、1 GiB 刷洗开发协议：6 例等权平均 MFU 66.29%、MBU 34.55%，平均耗时 178.0 微秒；`llama-8b-short-float16/bfloat16` 47.7/48.5 微秒（MFU 48.2%/47.4%），`llama-8b-long-float16/bfloat16` 242.0/242.6 微秒（MFU 75.8%/75.6%），`llama-70b-long-bfloat16` 242.4 微秒（75.7%），`llama-8b-long-mha-bfloat16` 244.9 微秒（74.9%）。

## 局限与回退

短例受小形状固定开销与因果 tile 利用率限制，MFU 约 48%，拉低 6 例平均；长例约 75%～76%，尚未达到 80% 目标。非官方参数组合只有纯 PyTorch 回退，未做性能优化；mask 形状固定要求 2048×2048。

## 下一步

优先降低短例固定开销与长例 tile 利用率差距；评估在 OpenTileIR 侧按形状调优或结合公开库其他接口，保持因果 LSE 精度与 6 例全通过。

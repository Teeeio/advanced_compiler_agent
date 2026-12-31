# GQADenseWithLSEFwdOp

[项目进度](../README.md) · [提交材料 72bedc15](https://github.com/Teeeio/advanced_compiler_agent/tree/72bedc15b82cac1b44581c3a340c928ec503a0bc/operators/GQADenseWithLSEFwdOp/submission) · 2026-12-31

[![GQADenseWithLSEFwdOp · MFU 与用例覆盖](../versions/GQADenseWithLSEFwdOp/72bedc15b82cac1b44581c3a340c928ec503a0bc.svg)](../versions/GQADenseWithLSEFwdOp/72bedc15b82cac1b44581c3a340c928ec503a0bc.svg)

**自动摘录**　本轮　OpenTileIR 路线进度：官方 6 例改用公开推理注意力算子并直接输出 LSE，省掉训练接口后的切片、log… · 瓶颈　6 例平均 MFU 66.29% 低于 80%：短例约 48% 拉低平均，长例约 75%～76%

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 6 例，正确性通过 6 例。

**平均 MFU 66.289%**，距 80% 目标还差 13.711 个百分点。

已测 6 例中，0 例的 MFU 达到 80%。最低的两例依次为 `llama-8b-short-bfloat16`（47.426%）、`llama-8b-short-float16`（48.218%）。

**当前阻塞**　6 例平均 MFU 66.29% 低于 80%：短例约 48% 拉低平均，长例约 75%～76%；回退路径未优化，其他形状未验证。

**下一步**　优先降低短例固定开销与长例 tile 利用率差距，评估按形状调优公开注意力接口或 OpenTileIR 方案；保持 6 例全部输出通过门槛。

**提交说明**　OpenTileIR 路线进度：官方 6 例改用公开推理注意力算子并直接输出 LSE，省掉训练接口后的切片、log、加法三个核。6/6 验证通过，平均 MFU 66.29%、MBU 34.55%，平均耗时 178.0 微秒；短例 MFU 约 48%，长例约 75%～76%，未达 MFU 80%。

[本路线历史最佳 66.289%](https://github.com/Teeeio/advanced_compiler_agent/commit/72bedc15b82cac1b44581c3a340c928ec503a0bc)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 1/1 · MFU 75.700%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 242.375 | 75.700% | -4.300 |

### Llama 8B · 性能已测 5/5 · MFU 64.406%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 242.600 | 75.630% | -4.370 |
| `llama-8b-long-float16` | is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 241.955 | 75.832% | -4.168 |
| `llama-8b-long-mha-bfloat16` | is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 244.876 | 74.927% | -5.073 |
| `llama-8b-short-bfloat16` | is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.01562 | opentile | 48.465 | 47.426% | -32.574 |
| `llama-8b-short-float16` | is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.001953 | opentile | 47.669 | 48.218% | -31.782 |

## 提交者的分析与经验

### GQADenseWithLSEFwdOp · OpenTileIR 经验

### 优化原理

官方 6 例都是因果 GQA/MHA 前向并同时输出自然对数 LSE。此前 AscendNPU-IR 版本（S1）历史开发口径 MFU 约 49.95%，本轮改为调用公开推理注意力算子 `npu_fused_infer_attention_score`，开启 `softmax_lse_flag=True` 直接得到 LSE（形状 `[B,H,Sq,1]`，squeeze 后即 `[B,H,Sq]`），省掉从 `softmax_max/softmax_sum` 再算 `log` 与加法两个额外核；因果短序列继续使用 `sparse_mode=2` 与共享 2048×2048 上三角掩码。

尝试过训练用 `npu_fusion_attention` 再自行计算 LSE：注意力主核更快一些，但 StridedSlice、Log、Add 三个额外核在长例共约 27 微秒，总耗时反而高于推理算子直接输出 LSE，因此采用推理算子。

### 实测结果

官方 6 例全部验证通过（o 最大绝对误差 fp16 0.00195/bf16 0.0156，LSE 约 1e-6）。3 预热、15 样本、1 GiB 刷洗开发协议：6 例等权平均 MFU 66.29%、MBU 34.55%，平均耗时 178.0 微秒；`llama-8b-short-float16/bfloat16` 47.7/48.5 微秒（MFU 48.2%/47.4%），`llama-8b-long-float16/bfloat16` 242.0/242.6 微秒（MFU 75.8%/75.6%），`llama-70b-long-bfloat16` 242.4 微秒（75.7%），`llama-8b-long-mha-bfloat16` 244.9 微秒（74.9%）。

### 局限与回退

短例受小形状固定开销与因果 tile 利用率限制，MFU 约 48%，拉低 6 例平均；长例约 75%～76%，尚未达到 80% 目标。非官方参数组合只有纯 PyTorch 回退，未做性能优化；mask 形状固定要求 2048×2048。

### 下一步

优先降低短例固定开销与长例 tile 利用率差距；评估在 OpenTileIR 侧按形状调优或结合公开库其他接口，保持因果 LSE 精度与 6 例全通过。

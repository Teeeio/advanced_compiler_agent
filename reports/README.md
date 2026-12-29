# 75 算子进度

已提交 **30/75** · 待提交 45 · 阻塞 7 · 验收候选 11 · 已验收 0

[项目入门](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/quickstart.md) · [提交指南](https://github.com/Teeeio/advanced_compiler_agent/blob/team/CONTRIBUTING.md) · [Agent 约定](https://github.com/Teeeio/advanced_compiler_agent/blob/team/AGENTS.md)

点算子查看模型分组、逐例结果和经验。按同版全部用例等权平均。开发实测达到目标后仍需确认验收。

| 负责人 | 算子 | 路线 | 阶段与状态 | 性能实测 | 当前均值 | 目标 | 差值（百分点） | 最佳 | 更新 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| guoyihua | [AddFwdOp](operators/AddFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 95.441% | 90% | +5.441 | 95.441% | 2026-12-28 |
| guoyihua | [CausalConv1dFwdOp](operators/CausalConv1dFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 5/5 | MBU 90.509% | 90% | +0.509 | 90.509% | 2026-12-28 |
| guoyihua | [DSAPagedFwdOp](operators/DSAPagedFwdOp.md) | AscendNPU-IR | S3 性能优化 · 推进中 | 3/3 | MBU 18.105% | 90% | -71.895 | 18.105% | 2026-12-29 |
| guoyihua | [DeltaNetChunkBwdOp](operators/DeltaNetChunkBwdOp.md) | AscendNPU-IR | S3 性能优化 · 推进中 | 9/9 | MBU 24.677% | 90% | -65.323 | 24.677% | 2026-12-29 |
| guoyihua | [MHADecodePagedWithKVCacheFwdOp](operators/MHADecodePagedWithKVCacheFwdOp.md) | AscendNPU-IR | S3 性能优化 · 推进中 | 7/7 | MBU 40.877% | 90% | -49.123 | 40.877% | 2026-12-29 |
| guoyihua | [MHCPostFwdOp](operators/MHCPostFwdOp.md) | AscendNPU-IR | S3 性能优化 · 推进中 | 3/3 | MBU 3.552% | 90% | -86.448 | 3.552% | 2026-12-29 |
| guoyihua | [MoEExpertMLPFwdOp](operators/MoEExpertMLPFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 90.868% | 90% | +0.868 | 90.868% | 2026-12-28 |
| guoyihua | [TopPMaskFwdOp](operators/TopPMaskFwdOp.md) | AscendNPU-IR | S3 性能优化 · 推进中 | 9/9 | MBU 22.377% | 90% | -67.623 | 22.377% | 2026-12-29 |
| lvpanhao | [ChainSpeculativeSamplingFwdOp](operators/ChainSpeculativeSamplingFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 7 例） | MBU — | 90% | — | — | 2026-12-29 |
| wangsicheng | [DeltaNetFwdOp](operators/DeltaNetFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 18 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [FP8QuantPerTokenGroupFwdOp](operators/FP8QuantPerTokenGroupFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 5 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [FusedMoESharedExpertFwdOp](operators/FusedMoESharedExpertFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 23/23 | MBU 90.226% | 90% | +0.226 | 90.226% | 2026-12-28 |
| wangsicheng | [GLAFwdOp](operators/GLAFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 12 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [GQADenseFwdOp](operators/GQADenseFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 29 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [IndexedExpertMLPFwdOp](operators/IndexedExpertMLPFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 8/8 | MBU 94.820% | 90% | +4.820 | 94.820% | 2026-12-29 |
| wangsicheng | [MLAVarlenFwdOp](operators/MLAVarlenFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [SSDRecurrentFwdOp](operators/SSDRecurrentFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 4/4 | MBU 90.321% | 90% | +0.321 | 90.321% | 2026-12-29 |
| wangsicheng | [TopKTopPMaskFwdOp](operators/TopKTopPMaskFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 8 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangyikang | [DeltaNetRecurrentFwdOp](operators/DeltaNetRecurrentFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 8/8 | MBU 42.840% | 90% | -47.160 | 42.840% | 2026-12-29 |
| wangyikang | [GLAChunkBwdOp](operators/GLAChunkBwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 8/8 | MBU 20.912% | 90% | -69.088 | 20.912% | 2026-12-29 |
| wangyikang | [GQABwdOp](operators/GQABwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 16/16 | MBU 24.847% | 90% | -65.153 | 24.847% | 2026-12-29 |
| wangyikang | [GemmFwdOp](operators/GemmFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 20/20 | MBU 56.992% | 90% | -33.008 | 56.992% | 2026-12-29 |
| wangyikang | [HadamardTransformFwdOp](operators/HadamardTransformFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 7/7 | MBU 98.519% | 90% | +8.519 | 98.519% | 2026-12-28 |
| wangyikang | [MoEGroupedGemmFwdOp](operators/MoEGroupedGemmFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 17/17 | MBU 95.389% | 90% | +5.389 | 95.389% | 2026-12-28 |
| wangyikang | [MoEPostPermuteFwdOp](operators/MoEPostPermuteFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 9/9 | MBU 18.190% | 90% | -71.810 | 18.190% | 2026-12-29 |
| wangyikang | [RMSNormFwdOp](operators/RMSNormFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 34/34 | MBU 105.618% | 90% | +15.618 | 105.618% | 2026-12-28 |
| wangyikang | [TopKMaskFwdOp](operators/TopKMaskFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 9/9 | MBU 11.995% | 90% | -78.005 | 11.995% | 2026-12-29 |
| wuzhipeng | [AmaxFwdOp](operators/AmaxFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 5/5 | MBU 77.863% | 90% | -12.137 | 77.863% | 2026-12-29 |
| wuzhipeng | [FusedMoEExpertsFwdOp](operators/FusedMoEExpertsFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 91.166% | 90% | +1.166 | 91.166% | 2026-12-25 |
| wuzhipeng | [FusedMoEFwdOp](operators/FusedMoEFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 90.103% | 90% | +0.103 | 90.103% | 2026-12-25 |

## 阻塞与下一步

- **AddFwdOp**　保持当前实现；共享卡复测存在个别样本外部抖动，等待维护者按正式锁频协议复测 12 例并核对环境与源码指纹。
- **CausalConv1dFwdOp**　保持当前实现；4K 用例仍低于 90%，整体余量较小，等待维护者按正式锁频协议复测 5 例并核对环境与源码指纹。
- **DSAPagedFwdOp**　保持 v21 实现并记录非矩阵段与矩阵段串行瓶颈；后续在非矩阵/矩阵重叠与 K/V 驻留上继续优化，等待维护者同步 MFU/50% 口径并按正式锁频协议复测。
- **DeltaNetChunkBwdOp**　保持当前最终生产实现并记录递推段逐块串行同步链、带宽未饱和瓶颈；后续评估递推分段/流水重叠或转 OpenTileIR，等待正式锁频协议复测。
- **MHADecodePagedWithKVCacheFwdOp**　保持 v9 实现并记录小用例启动/波次地板与 b16 贴带宽墙瓶颈；后续评估切分+汇总跨核融合与形状特化，等待正式锁频协议复测。
- **MHCPostFwdOp**　保持当前最终生产实现并记录极小流量/launch floor 瓶颈；后续评估跨核融合、形状特化或转 OpenTileIR，等待正式锁频协议复测。
- **MoEExpertMLPFwdOp**　保持当前实现；prefill 用例仍低于 90%，整体余量 0.87 个百分点，等待维护者按正式锁频协议复测 11 例并核对环境与源码指纹。
- **TopPMaskFwdOp**　保持 v13 实现并记录多遍全词表扫描与逐位一致门禁瓶颈；后续在减少扫描遍数、权重路径或转 OpenTileIR 上继续探索，等待正式锁频协议复测。
- **ChainSpeculativeSamplingFwdOp**　按新仓官方 7 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **DeltaNetFwdOp**　确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测。
- **FP8QuantPerTokenGroupFwdOp**　按 FP8QuantFwdOp 的种子验证量化输出和缩放系数，核对 BF16 与 FP16 分支。
- **FusedMoESharedExpertFwdOp**　复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件。
- **GLAFwdOp**　先验证解码及非整块的预填充，再逐例核对 12 个输出集合。
- **GQADenseFwdOp**　先验证 prefill-scaled-float8_e4m3fn-float16 的输出类型，再测解码与预填充两条路径。
- **IndexedExpertMLPFwdOp**　在锁频、独占条件下复测八例，核对 Qwen3 t32 两种精度的波动、活跃专家数和路由统计路径。
- **MLAVarlenFwdOp**　分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例。
- **SSDRecurrentFwdOp**　在锁频、独占条件下重测四例，核对每轮状态重置、两例 1p3b 的波动及 2p7b 的声明流量。
- **TopKTopPMaskFwdOp**　先验证单行 BF16、FP32 的拆分分支及其它 6 例的回退路径，重测高波动用例并核对 TopKMask 注册。
- **DeltaNetRecurrentFwdOp**　受阻于小批量 5 例耗时 3.5～5.8 微秒受启动固定开销限制；b8 大形状约 67%～75% MBU；与旧 AscendNPU-IR 路线 56.66% 仍有差距。 集中优化 b8 大形状状态矩阵搬运效率，目标把平均 MBU 提升到旧路线 56.66% 以上；改动需在 8 例全量同时核对延迟与 MBU。
- **GLAChunkBwdOp**　受阻于跨块状态递推仍只按 batch×head 并行，剩余约四成耗时；安全矩阵乘与状态工作区降为输入精度后门控大矩阵乘仍占主要计算，平均 MBU 20.91% 低于 90%；其他 chunk_size 未验证。 继续压缩跨块状态递推（约四成耗时）并评估两段流水或分组扫描的实用方案；以 train-16k-bfloat16 低于 0.76 毫秒且 8 例误差仍通过为保留门槛。
- **GQABwdOp**　受阻于长序列为计算受限，平均带宽指标受算力上限限制；特例 bf16 用 fp16 库路径后有输入/输出转换开销；默认成绩含公开融合注意力反向库路径。 在强制 OpenTileIR 内核路径减少因果对角块浪费与向量作用域，并评估把库快路径扩展到更多形状；每项用 llama-8b-short-mha-bfloat16 做精度门禁。
- **GemmFwdOp**　受阻于平均 MBU 56.99% 低于 90%；大预填为算力受限，小形状受分块/尾块限制；部分形状使用公开库快路径，全 OpenTileIR 路径约 45% MBU。 优先优化 prefill-qkv-a 的 N=2112 尾块并行度和 square-1k 非转置小分块流水，并继续核对混合库路径与全 OpenTileIR 路径差距。
- **HadamardTransformFwdOp**　保持当前实现；等待维护者确认 L2 口径并按正式锁频协议复测 7 例。
- **MoEGroupedGemmFwdOp**　保持当前实现；等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。
- **MoEPostPermuteFwdOp**　受阻于9 例中 5 个小用例声明字节仅 25～37 KB，约 2 微秒启动固定开销使单例 MBU 不足 1%；ds-v3-ep8-t100 约 75%，平均 90% 在现有用例下不可达。 重点优化 ds-v3-ep8-t100 两例隐藏维分块与权重预取，降低 prefill-t512 固定开销；以两例延迟下降且 9 例平均 MBU 提升为保留标准。
- **RMSNormFwdOp**　保持当前实现；等待维护者按正式锁频协议复测全部 34 例并核对环境与源码指纹。
- **TopKMaskFwdOp**　受阻于没有硬件直方图原语，需多次整行统计，平均 MBU 仍低；混合 k 大值行回退整范围二分决定 gpt2/deepseek 延迟；批量较大用例已快于 torch.topk 加掩码。 优先在 OpenTileIR 侧寻找分桶/计数原语替代每行多遍整行扫描，并把混合大 k 行改为自适应分桶；以 b256/qwen 逐位正确且平均 MBU 超过 15% 为门槛。
- **AmaxFwdOp**　受阻于连续版距 90% 差 12.137 个百分点。R14 两个 4 MiB 短例平均仅 59.405%，固定后三例时需达到 87.031%。非连续输出的验收资格尚未确认。 阶段收尾。出现新的冷读路径或同条件参考实现后，先确认输出布局，再验证两个短例的联合预算。通过后再做五例同卡正反序对照。
- **FusedMoEExpertsFwdOp**　重点复核预填充及非均匀路由，补齐正式计时条件。
- **FusedMoEFwdOp**　优先在满足验收条件的环境复核临界成绩。

## 尚未按新流程提交

原登记人来自历史交付清单。新负责人以实际提交为准。

| 原登记人 | 算子与用例清单 | 主指标 | 目标 | 用例数 |
|---|---|---|---:|---:|
| duanyingjun | [DSADenseFwdOp](operators/DSADenseFwdOp.md) | MFU | 50% | 17 |
| duanyingjun | [FFTC2CFwdOp](operators/FFTC2CFwdOp.md) | MBU | 90% | 10 |
| duanyingjun | [FusedTopKFwdOp](operators/FusedTopKFwdOp.md) | MBU | 90% | 17 |
| duanyingjun | [GDNFwdOp](operators/GDNFwdOp.md) | MFU | 80% | 278 |
| duanyingjun | [GLAChunkFwdOp](operators/GLAChunkFwdOp.md) | MFU | 80% | 8 |
| duanyingjun | [GQADenseWithLSEFwdOp](operators/GQADenseWithLSEFwdOp.md) | MFU | 80% | 6 |
| duanyingjun | [MHCPreFwdOp](operators/MHCPreFwdOp.md) | MBU | 90% | 3 |
| duanyingjun | [MoEPrePermuteFwdOp](operators/MoEPrePermuteFwdOp.md) | MBU | 90% | 7 |
| duanyingjun | [NSATopKVarlenFwdOp](operators/NSATopKVarlenFwdOp.md) | MBU | 90% | 10 |
| duanyingjun | [SSDChunkScanFwdOp](operators/SSDChunkScanFwdOp.md) | MFU | 80% | 4 |
| duanyingjun | [SamplingFromProbsFwdOp](operators/SamplingFromProbsFwdOp.md) | MBU | 90% | 7 |
| fanfangfei | [CausalConv1dUpdateFwdOp](operators/CausalConv1dUpdateFwdOp.md) | MBU | 90% | 4 |
| fanfangfei | [DeltaNetChunkFwdOp](operators/DeltaNetChunkFwdOp.md) | MBU | 90% | 9 |
| fanfangfei | [GQAPagedFwdOp](operators/GQAPagedFwdOp.md) | MBU | 80% | 36 |
| fanfangfei | [GQAVarlenFwdOp](operators/GQAVarlenFwdOp.md) | MBU | 80% | 39 |
| fanfangfei | [MLAKVCacheWriteFwdOp](operators/MLAKVCacheWriteFwdOp.md) | MBU | 90% | 6 |
| fanfangfei | [MLAPagedFwdOp](operators/MLAPagedFwdOp.md) | MFU | 80% | 6 |
| fanfangfei | [Mamba2FwdOp](operators/Mamba2FwdOp.md) | MBU | 90% | 8 |
| fanfangfei | [MergeAttentionStatesFwdOp](operators/MergeAttentionStatesFwdOp.md) | MBU | 90% | 5 |
| fanfangfei | [NSAVarlenFwdOp](operators/NSAVarlenFwdOp.md) | MBU | 50% | 4 |
| fanfangfei | [SelectiveScanFwdOp](operators/SelectiveScanFwdOp.md) | MBU | 90% | 9 |
| fanfangfei | [TopKSelectFwdOp](operators/TopKSelectFwdOp.md) | MBU | 50% | 3 |
| guoyihua | [GLARecurrentFwdOp](operators/GLARecurrentFwdOp.md) | MBU | 90% | 8 |
| guoyihua | [PagedKVCacheGatherFwdOp](operators/PagedKVCacheGatherFwdOp.md) | MBU | 90% | 7 |
| guoyihua | [SSDStatePassingFwdOp](operators/SSDStatePassingFwdOp.md) | MBU | 90% | 6 |
| liqianrui | [Conv2dFwdOp](operators/Conv2dFwdOp.md) | MFU | 80% | 31 |
| liqianrui | [FP8LightningIndexerFwdOp](operators/FP8LightningIndexerFwdOp.md) | MFU | 90% | 18 |
| liqianrui | [GQADenseBwdOp](operators/GQADenseBwdOp.md) | MFU | 90% | 16 |
| liqianrui | [KDAFwdOp](operators/KDAFwdOp.md) | MBU | 90% | 28 |
| liqianrui | [MLADecodeWithKVCacheFwdOp](operators/MLADecodeWithKVCacheFwdOp.md) | MFU | 90% | 26 |
| liqianrui | [MinPMaskFwdOp](operators/MinPMaskFwdOp.md) | MBU | 90% | 8 |
| liqianrui | [MoEGroupedGemmFP8FwdOp](operators/MoEGroupedGemmFP8FwdOp.md) | MBU | 90% | 14 |
| liqianrui | [NSACompressedVarlenFwdOp](operators/NSACompressedVarlenFwdOp.md) | MBU | 90% | 3 |
| liqianrui | [SSDChunkCumsumFwdOp](operators/SSDChunkCumsumFwdOp.md) | MBU | 90% | 5 |
| liqianrui | [SSDChunkStateFwdOp](operators/SSDChunkStateFwdOp.md) | MBU | 90% | 6 |
| lvpanhao | [EngramDecodeFwdOp](operators/EngramDecodeFwdOp.md) | MBU | 90% | 3 |
| lvpanhao | [EngramGateConvBwdOp](operators/EngramGateConvBwdOp.md) | MBU | 80% | 4 |
| lvpanhao | [EngramGateConvFwdOp](operators/EngramGateConvFwdOp.md) | MBU | 80% | 4 |
| lvpanhao | [MLADenseBwdOp](operators/MLADenseBwdOp.md) | MBU | 90% | 5 |
| lvpanhao | [MLAVarlenBwdOp](operators/MLAVarlenBwdOp.md) | MBU | 90% | 4 |
| lvpanhao | [MoEPermuteAlignFwdOp](operators/MoEPermuteAlignFwdOp.md) | MBU | 90% | 12 |
| lvpanhao | [PagedKVCacheWriteFwdOp](operators/PagedKVCacheWriteFwdOp.md) | MBU | 90% | 7 |
| lvpanhao | [RoPEFwdOp](operators/RoPEFwdOp.md) | MBU | 90% | 7 |
| lvpanhao | [SSDChunkCouplingFwdOp](operators/SSDChunkCouplingFwdOp.md) | MBU | 90% | 3 |
| lvpanhao | [SharedExpertMLPFwdOp](operators/SharedExpertMLPFwdOp.md) | MBU | 90% | 6 |

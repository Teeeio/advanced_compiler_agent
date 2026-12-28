# 75 算子进度

已提交 **24/75** · 待提交 51 · 阻塞 5 · 验收候选 9 · 已验收 0

[项目入门](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/quickstart.md) · [提交指南](https://github.com/Teeeio/advanced_compiler_agent/blob/team/CONTRIBUTING.md) · [Agent 约定](https://github.com/Teeeio/advanced_compiler_agent/blob/team/AGENTS.md)

点算子查看模型分组、逐例结果和经验。按同版全部用例等权平均。开发实测达到目标后仍需确认验收。

| 负责人 | 算子 | 路线 | 阶段与状态 | 性能实测 | 当前均值 | 目标 | 差值（百分点） | 最佳 | 更新 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| guoyihua | [AddFwdOp](operators/AddFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 95.441% | 90% | +5.441 | 95.441% | 2026-12-28 |
| guoyihua | [CausalConv1dFwdOp](operators/CausalConv1dFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 5/5 | MBU 90.509% | 90% | +0.509 | 90.509% | 2026-12-28 |
| guoyihua | [MoEExpertMLPFwdOp](operators/MoEExpertMLPFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 90.868% | 90% | +0.868 | 90.868% | 2026-12-28 |
| wangsicheng | [DeltaNetFwdOp](operators/DeltaNetFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 18 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [FP8QuantPerTokenGroupFwdOp](operators/FP8QuantPerTokenGroupFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 5 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [FusedMoESharedExpertFwdOp](operators/FusedMoESharedExpertFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 23/23 | MBU 90.226% | 90% | +0.226 | 90.226% | 2026-12-28 |
| wangsicheng | [GLAFwdOp](operators/GLAFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 12 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [GQADenseFwdOp](operators/GQADenseFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 29 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [IndexedExpertMLPFwdOp](operators/IndexedExpertMLPFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 8 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [MLAVarlenFwdOp](operators/MLAVarlenFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [MoEPostPermuteFwdOp](operators/MoEPostPermuteFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 9 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [SSDRecurrentFwdOp](operators/SSDRecurrentFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [TopKMaskFwdOp](operators/TopKMaskFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 9 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [TopKTopPMaskFwdOp](operators/TopKTopPMaskFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 8 例） | MBU — | 90% | — | — | 2026-12-28 |
| wangyikang | [DeltaNetRecurrentFwdOp](operators/DeltaNetRecurrentFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 8/8 | MBU 56.756% | 90% | -33.244 | 56.756% | 2026-12-28 |
| wangyikang | [GLAChunkBwdOp](operators/GLAChunkBwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 8/8 | MBU 7.478% | 90% | -82.522 | 7.478% | 2026-12-28 |
| wangyikang | [GQABwdOp](operators/GQABwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 16/16 | MBU 32.499% | 90% | -57.501 | 32.499% | 2026-12-28 |
| wangyikang | [GemmFwdOp](operators/GemmFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 20/20 | MBU 60.791% | 90% | -29.209 | 60.791% | 2026-12-28 |
| wangyikang | [HadamardTransformFwdOp](operators/HadamardTransformFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 7/7 | MBU 98.519% | 90% | +8.519 | 98.519% | 2026-12-28 |
| wangyikang | [MoEGroupedGemmFwdOp](operators/MoEGroupedGemmFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 17/17 | MBU 95.389% | 90% | +5.389 | 95.389% | 2026-12-28 |
| wangyikang | [RMSNormFwdOp](operators/RMSNormFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 34/34 | MBU 105.618% | 90% | +15.618 | 105.618% | 2026-12-28 |
| wuzhipeng | [AmaxFwdOp](operators/AmaxFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 5/5 | MBU 76.216% | 90% | -13.784 | 76.216% | 2026-12-25 |
| wuzhipeng | [FusedMoEExpertsFwdOp](operators/FusedMoEExpertsFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 91.166% | 90% | +1.166 | 91.166% | 2026-12-25 |
| wuzhipeng | [FusedMoEFwdOp](operators/FusedMoEFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 90.103% | 90% | +0.103 | 90.103% | 2026-12-25 |

## 阻塞与下一步

- **AddFwdOp**　保持当前实现；共享卡复测存在个别样本外部抖动，等待维护者按正式锁频协议复测 12 例并核对环境与源码指纹。
- **CausalConv1dFwdOp**　保持当前实现；4K 用例仍低于 90%，整体余量较小，等待维护者按正式锁频协议复测 5 例并核对环境与源码指纹。
- **MoEExpertMLPFwdOp**　保持当前实现；prefill 用例仍低于 90%，整体余量 0.87 个百分点，等待维护者按正式锁频协议复测 11 例并核对环境与源码指纹。
- **DeltaNetFwdOp**　确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测。
- **FP8QuantPerTokenGroupFwdOp**　按 FP8QuantFwdOp 的种子验证量化输出和缩放系数，核对 BF16 与 FP16 分支。
- **FusedMoESharedExpertFwdOp**　复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件。
- **GLAFwdOp**　先验证解码及非整块的预填充，再逐例核对 12 个输出集合。
- **GQADenseFwdOp**　先验证 prefill-scaled-float8_e4m3fn-float16 的输出类型，再测解码与预填充两条路径。
- **IndexedExpertMLPFwdOp**　分别验证 t1 直连和 t32、t64 分组路径，核对实际加载的四个入口及两种精度，再测全部 8 例。
- **MLAVarlenFwdOp**　分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例。
- **MoEPostPermuteFwdOp**　先测 decode-t32-bfloat16-bfloat16 和 decode-t32-float16-float16，核对输出类型及缩放只执行一次。
- **SSDRecurrentFwdOp**　先验证 scans.py 选中的实现及最终状态，再对 4 例逐一验证并计时。
- **TopKMaskFwdOp**　在独立基座上验证 9 例，再与 TopKTopP 的新版包装器做共存检查。
- **TopKTopPMaskFwdOp**　先验证单行 BF16、FP32 的拆分分支及其它 6 例的回退路径，重测高波动用例并核对 TopKMask 注册。
- **DeltaNetRecurrentFwdOp**　受阻于大 batch 已达 91%～94%，但 b1 的 5 个小形状只有 2.8～5.2 µs 固定启动开销，8 例等权平均仅约 56.8%；AscendNPU-IR 下难以互补，等待转 OpenTileIR。 当前 AscendNPU-IR 下小 batch 无更大优化杠杆；转入 OpenTileIR 后优先验证单次发射/流水启动方案。
- **GLAChunkBwdOp**　受阻于跨 chunk 状态梯度串行链、小矩阵乘效率低与中间流量大，AscendNPU-IR 下多轮 BMM/尾块/扫描原语尝试无收益，平均 MBU 仅约 7.5%；需转 OpenTileIR 或新算法。 等待转 OpenTileIR，从减少串行状态梯度链与中间张量流量入手重构；当前版本保留为回退基线。
- **GQABwdOp**　受阻于融合反向已把平均耗时降到约 387 µs，但官方声明字节口径 MBU 仅约 32.5%，短例/多头流水填排与 Delta、清零固定开销仍在；AscendNPU-IR 下无更大杠杆，等待转 OpenTileIR。 保留融合反向候选；转 OpenTileIR 后处理短例流水填排与固定开销，当前 AscendNPU-IR 下不再微调。
- **GemmFwdOp**　受阻于AscendNPU-IR 下 28 核调度与现有分块已接近收益上限；声明字节口径平均 MBU 仅约 60.8%，90% 目标受算力受限大预填与固定启动小形状共同限制，等待转 OpenTileIR。 当前 AscendNPU-IR 下缺少大杠杆改动；按团队安排收尾后转 OpenTileIR，先核对大预填与小 decode 的不同瓶颈再决定是否重做。
- **HadamardTransformFwdOp**　保持当前实现；等待维护者确认 L2 口径并按正式锁频协议复测 7 例。
- **MoEGroupedGemmFwdOp**　保持当前实现；等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。
- **RMSNormFwdOp**　保持当前实现；等待维护者按正式锁频协议复测全部 34 例并核对环境与源码指纹。
- **AmaxFwdOp**　受阻于等待空闲且稳定的 950PR，独占和锁频待确认。 先测长序列 BF16，再做三维 FP16 交错对照。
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
| guoyihua | [DSAPagedFwdOp](operators/DSAPagedFwdOp.md) | MBU | 90% | 3 |
| guoyihua | [DeltaNetChunkBwdOp](operators/DeltaNetChunkBwdOp.md) | MBU | 90% | 9 |
| guoyihua | [GLARecurrentFwdOp](operators/GLARecurrentFwdOp.md) | MBU | 90% | 8 |
| guoyihua | [MHADecodePagedWithKVCacheFwdOp](operators/MHADecodePagedWithKVCacheFwdOp.md) | MBU | 90% | 7 |
| guoyihua | [MHCPostFwdOp](operators/MHCPostFwdOp.md) | MBU | 90% | 3 |
| guoyihua | [PagedKVCacheGatherFwdOp](operators/PagedKVCacheGatherFwdOp.md) | MBU | 90% | 7 |
| guoyihua | [SSDStatePassingFwdOp](operators/SSDStatePassingFwdOp.md) | MBU | 90% | 6 |
| guoyihua | [TopPMaskFwdOp](operators/TopPMaskFwdOp.md) | MBU | 90% | 9 |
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
| lvpanhao | [ChainSpeculativeSamplingFwdOp](operators/ChainSpeculativeSamplingFwdOp.md) | MBU | 90% | 7 |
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

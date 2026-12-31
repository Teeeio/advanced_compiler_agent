# 75 算子进度

已提交 **72/75** · 待提交 3 · 阻塞 14 · 验收候选 19 · 已验收 0

[项目入门](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/quickstart.md) · [提交指南](https://github.com/Teeeio/advanced_compiler_agent/blob/team/CONTRIBUTING.md) · [Agent 约定](https://github.com/Teeeio/advanced_compiler_agent/blob/team/AGENTS.md) · [问题与共用优化建议](problems.md)

点算子查看模型分组、逐例结果和经验。按同版全部用例等权平均。开发实测达到目标后仍需确认验收。[统一验收与复测](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/acceptance/README.md)按访存型 MBU、计算受限型 MFU 复核。

| 负责人 | 算子 | 路线 | 阶段与状态 | 性能实测 | 当前均值 | 目标 | 差值（百分点） | 最佳 | 更新 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| duanyingjun | [DSADenseFwdOp](operators/DSADenseFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 17 例） | MFU — | 50% | — | — | 2026-12-29 |
| duanyingjun | [FFTC2CFwdOp](operators/FFTC2CFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 10 例） | MBU — | 90% | — | — | 2026-12-29 |
| duanyingjun | [FusedTopKFwdOp](operators/FusedTopKFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 17 例） | MBU — | 90% | — | — | 2026-12-29 |
| duanyingjun | [GDNFwdOp](operators/GDNFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 278 例） | MFU — | 80% | — | — | 2026-12-29 |
| duanyingjun | [GLAChunkFwdOp](operators/GLAChunkFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 8 例） | MFU — | 80% | — | — | 2026-12-29 |
| duanyingjun | [MHCPreFwdOp](operators/MHCPreFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 3 例） | MBU — | 90% | — | — | 2026-12-29 |
| duanyingjun | [MoEPrePermuteFwdOp](operators/MoEPrePermuteFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 7 例） | MBU — | 90% | — | — | 2026-12-29 |
| duanyingjun | [NSATopKVarlenFwdOp](operators/NSATopKVarlenFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 10 例） · 旧版记录，当前提交用 `nsa-topk-a40-legacy` | MBU — | 90% | — | — | 2026-12-29 |
| duanyingjun | [SSDChunkScanFwdOp](operators/SSDChunkScanFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） · 旧版记录，当前提交用 `ssd-scan-fused-1222` | MFU — | 80% | — | — | 2026-12-29 |
| duanyingjun | [SamplingFromProbsFwdOp](operators/SamplingFromProbsFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 7 例） | MBU — | 90% | — | — | 2026-12-29 |
| fanfangfei | [CausalConv1dUpdateFwdOp](operators/CausalConv1dUpdateFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 4/4 | MBU 6.453% | 90% | -83.547 | 6.453% | 2026-12-31 |
| fanfangfei | [GQAPagedFwdOp](operators/GQAPagedFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 36/36 | MBU 27.187% | 80% | -52.813 | 27.187% | 2026-12-31 |
| fanfangfei | [GQAVarlenFwdOp](operators/GQAVarlenFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 39/39 | MBU 9.386% | 80% | -70.614 | 9.386% | 2026-12-31 |
| fanfangfei | [MLAKVCacheWriteFwdOp](operators/MLAKVCacheWriteFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 6/6 | MBU 51.938% | 90% | -38.062 | 51.938% | 2026-12-31 |
| fanfangfei | [MLAPagedFwdOp](operators/MLAPagedFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 6/6 | MFU 25.770% | 80% | -54.230 | 25.770% | 2026-12-31 |
| fanfangfei | [MergeAttentionStatesFwdOp](operators/MergeAttentionStatesFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 5/5 | MBU 115.343% | 90% | +25.343 | 115.343% | 2026-12-29 |
| fanfangfei | [NSAVarlenFwdOp](operators/NSAVarlenFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 4/4 | MBU 5.319% | 50% | -44.681 | 5.319% | 2026-12-31 |
| fanfangfei | [PagedKVCacheGatherFwdOp](operators/PagedKVCacheGatherFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 7/7 | MBU 110.799% | 90% | +20.799 | 110.799% | 2026-12-29 |
| fanfangfei | [SelectiveScanFwdOp](operators/SelectiveScanFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 9/9 | MBU 11.612% | 90% | -78.388 | 11.612% | 2026-12-31 |
| fanfangfei | [TopKSelectFwdOp](operators/TopKSelectFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 3/3 | MBU 57.156% | 50% | +7.156 | 57.156% | 2026-12-29 |
| guoyihua | [AddFwdOp](operators/AddFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 95.441% | 90% | +5.441 | 95.441% | 2026-12-28 |
| guoyihua | [CausalConv1dFwdOp](operators/CausalConv1dFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 5/5 | MBU 90.509% | 90% | +0.509 | 90.509% | 2026-12-28 |
| guoyihua | [DSAPagedFwdOp](operators/DSAPagedFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 3 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [DeltaNetChunkBwdOp](operators/DeltaNetChunkBwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 9 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [GLARecurrentFwdOp](operators/GLARecurrentFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 8 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [MHADecodePagedWithKVCacheFwdOp](operators/MHADecodePagedWithKVCacheFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 7 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [MHCPostFwdOp](operators/MHCPostFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 3 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [MoEExpertMLPFwdOp](operators/MoEExpertMLPFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 90.868% | 90% | +0.868 | 90.868% | 2026-12-28 |
| guoyihua | [SSDStatePassingFwdOp](operators/SSDStatePassingFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 6 例） | MBU — | 90% | — | — | 2026-12-30 |
| guoyihua | [TopPMaskFwdOp](operators/TopPMaskFwdOp.md) | OpenTileIR | S1 迁移 · 待复验 | 待测（共 9 例） | MBU — | 90% | — | — | 2026-12-30 |
| liqianrui | [FP8LightningIndexerFwdOp](operators/FP8LightningIndexerFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 18/18 · 旧版记录，当前提交用 `fp8-lightning-c18-1210` | MFU 110.390% | 90% | +20.390 | 110.390% | 2026-12-31 |
| liqianrui | [GQADenseBwdOp](operators/GQADenseBwdOp.md) | OpenTileIR | S2 正确性验证 · 待技术复核 | 待测（共 16 例） | MFU — | 90% | — | — | 2026-12-31 |
| liqianrui | [MLADecodeWithKVCacheFwdOp](operators/MLADecodeWithKVCacheFwdOp.md) | OpenTileIR | S2 正确性验证 · 待技术复核 | 待测（共 26 例） · 旧版记录，当前提交用 `mla-decode-c101-isolated-ffts-v3` | MFU — | 90% | — | — | 2026-12-31 |
| liqianrui | [MinPMaskFwdOp](operators/MinPMaskFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 8/8 · 旧版记录，当前提交用 `minp-paired-ffts-legacy` | MBU 97.395% | 90% | +7.395 | 97.395% | 2026-12-31 |
| liqianrui | [NSACompressedVarlenFwdOp](operators/NSACompressedVarlenFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 3/3 · 旧版记录，当前提交用 `nsa-round-ffts-legacy` | MBU 99.235% | 90% | +9.235 | 99.235% | 2026-12-31 |
| liqianrui | [SSDChunkStateFwdOp](operators/SSDChunkStateFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 6/6 · 旧版记录，当前提交用 `ssd-state-graph-event-1210` | MBU 150.145% | 90% | +60.145 | 150.145% | 2026-12-31 |
| lvpanhao | [ChainSpeculativeSamplingFwdOp](operators/ChainSpeculativeSamplingFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 7 例） | MBU — | 90% | — | — | 2026-12-29 |
| lvpanhao | [EngramDecodeFwdOp](operators/EngramDecodeFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 3 例） | MBU — | 90% | — | — | 2026-12-29 |
| lvpanhao | [MLADenseBwdOp](operators/MLADenseBwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 5 例） | MBU — | 90% | — | — | 2026-12-29 |
| lvpanhao | [MLAVarlenBwdOp](operators/MLAVarlenBwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） | MBU — | 90% | — | — | 2026-12-29 |
| lvpanhao | [MoEGroupedGemmFP8FwdOp](operators/MoEGroupedGemmFP8FwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 14/14 | MBU 84.482% | 90% | -5.518 | 84.482% | 2026-12-31 |
| lvpanhao | [MoEPermuteAlignFwdOp](operators/MoEPermuteAlignFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 12 例） | MBU — | 90% | — | — | 2026-12-29 |
| lvpanhao | [RoPEFwdOp](operators/RoPEFwdOp.md) | AscendNPU-IR | S3 性能优化 · 待技术复核 | 7/7 · 旧版记录，当前提交用 `rope-round11` | MBU 61.074% | 90% | -28.926 | 61.074% | 2026-12-30 |
| lvpanhao | [SSDChunkCouplingFwdOp](operators/SSDChunkCouplingFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 3/3 · 旧版记录，当前提交用 `ssd-coupling-perf17` | MBU 93.595% | 90% | +3.595 | 93.595% | 2026-12-29 |
| lvpanhao | [SharedExpertMLPFwdOp](operators/SharedExpertMLPFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 6 例） | MBU — | 90% | — | — | 2026-12-30 |
| wangsicheng | [DeltaNetFwdOp](operators/DeltaNetFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 18/18 · 旧版记录，当前提交用 `deltanet-r4-ffts` | MBU 37.094% | 90% | -52.906 | 37.094% | 2026-12-30 |
| wangsicheng | [FP8QuantPerTokenGroupFwdOp](operators/FP8QuantPerTokenGroupFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 5/5 · 旧版记录，当前提交用 `fp8-quant-panel127` | MBU 28.778% | 90% | -61.222 | 28.778% | 2026-12-30 |
| wangsicheng | [FusedMoESharedExpertFwdOp](operators/FusedMoESharedExpertFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 23/23 · 旧版记录，当前提交用 `fused-moe-shared-r7-ffts` | MBU 90.226% | 90% | +0.226 | 90.226% | 2026-12-28 |
| wangsicheng | [GLAFwdOp](operators/GLAFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 12 例） · 旧版记录，当前提交用 `gla-fwd-r4-ffts` | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [GQADenseFwdOp](operators/GQADenseFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 29 例） · 旧版记录，当前提交用 `gqa-dense-r9-ffts` | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [IndexedExpertMLPFwdOp](operators/IndexedExpertMLPFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 8/8 · 旧版记录，当前提交用 `iem-panel127` | MBU 94.820% | 90% | +4.820 | 94.820% | 2026-12-29 |
| wangsicheng | [MLAVarlenFwdOp](operators/MLAVarlenFwdOp.md) | AscendNPU-IR | S1 迁移 · 待复验 | 待测（共 4 例） · 旧版记录，当前提交用 `mla-varlen-r2` | MBU — | 90% | — | — | 2026-12-28 |
| wangsicheng | [Mamba2FwdOp](operators/Mamba2FwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 8/8 | MBU 17.374% | 90% | -72.626 | 17.374% | 2026-12-31 |
| wangsicheng | [SSDRecurrentFwdOp](operators/SSDRecurrentFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 4/4 · 旧版记录，当前提交用 `ssd-recurrent-ffts-1221` | MBU 90.321% | 90% | +0.321 | 90.321% | 2026-12-29 |
| wangsicheng | [TopKTopPMaskFwdOp](operators/TopKTopPMaskFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 8/8 · 旧版记录，当前提交用 `topk-topp-mask-ffts-1221` | MBU 51.148% | 90% | -38.852 | 51.148% | 2026-12-30 |
| wangyikang | [DeltaNetChunkFwdOp](operators/DeltaNetChunkFwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 9/9 | MBU 12.122% | 90% | -77.878 | 12.122% | 2026-12-31 |
| wangyikang | [DeltaNetRecurrentFwdOp](operators/DeltaNetRecurrentFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 8/8 | MBU 42.840% | 90% | -47.160 | 42.840% | 2026-12-29 |
| wangyikang | [EngramGateConvBwdOp](operators/EngramGateConvBwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 4/4 | MBU 8.471% | 80% | -71.529 | 8.471% | 2026-12-31 |
| wangyikang | [EngramGateConvFwdOp](operators/EngramGateConvFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 4/4 | MBU 6.977% | 80% | -73.023 | 6.977% | 2026-12-31 |
| wangyikang | [GLAChunkBwdOp](operators/GLAChunkBwdOp.md) | OpenTileIR | S3 性能优化 · 推进中 | 8/8 · 旧版记录，当前提交用 `gla-chunk-bwd-a5-1217` | MBU 32.411% | 90% | -57.589 | 32.411% | 2026-12-30 |
| wangyikang | [GQABwdOp](operators/GQABwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 16/16 · 旧版记录，当前提交用 `gqa-bwd-a5-1217` | MBU 24.847% | 90% | -65.153 | 24.847% | 2026-12-29 |
| wangyikang | [GQADenseWithLSEFwdOp](operators/GQADenseWithLSEFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 6/6 | MFU 66.289% | 80% | -13.711 | 66.289% | 2026-12-31 |
| wangyikang | [GemmFwdOp](operators/GemmFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 20/20 · 旧版记录，当前提交用 `gemm-a5-1217` | MBU 56.992% | 90% | -33.008 | 56.992% | 2026-12-29 |
| wangyikang | [HadamardTransformFwdOp](operators/HadamardTransformFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 7/7 | MBU 98.519% | 90% | +8.519 | 98.519% | 2026-12-28 |
| wangyikang | [MoEGroupedGemmFwdOp](operators/MoEGroupedGemmFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 17/17 | MBU 95.389% | 90% | +5.389 | 95.389% | 2026-12-28 |
| wangyikang | [MoEPostPermuteFwdOp](operators/MoEPostPermuteFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 9/9 · 旧版记录，当前提交用 `moe-post-panel127` | MBU 18.190% | 90% | -71.810 | 18.190% | 2026-12-29 |
| wangyikang | [PagedKVCacheWriteFwdOp](operators/PagedKVCacheWriteFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 7/7 | MBU 48.404% | 90% | -41.596 | 48.404% | 2026-12-31 |
| wangyikang | [RMSNormFwdOp](operators/RMSNormFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 34/34 · 旧版记录，当前提交用 `rmsnorm-ffts-1217` | MBU 105.618% | 90% | +15.618 | 105.618% | 2026-12-28 |
| wangyikang | [TopKMaskFwdOp](operators/TopKMaskFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 9/9 · 旧版记录，当前提交用 `topk-mask-ffts-1221` | MBU 11.995% | 90% | -78.005 | 11.995% | 2026-12-29 |
| wuzhipeng | [AmaxFwdOp](operators/AmaxFwdOp.md) | OpenTileIR | S3 性能优化 · 阻塞 | 5/5 · 旧版记录，当前提交用 `amax-a5-1217` | MBU 77.863% | 90% | -12.137 | 77.863% | 2026-12-31 |
| wuzhipeng | [FusedMoEExpertsFwdOp](operators/FusedMoEExpertsFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 11/11 | MBU 91.166% | 90% | +1.166 | 91.166% | 2026-12-25 |
| wuzhipeng | [FusedMoEFwdOp](operators/FusedMoEFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待正式验收 | 12/12 | MBU 90.103% | 90% | +0.103 | 90.103% | 2026-12-25 |

## 阻塞与下一步

- **DSADenseFwdOp**　在合规 950PR 环境用官方 runner 对 17 例（先 ds-v32-kv2k-bfloat16、mla-d576-h128-kv8k-bfloat16）执行 --verify-only 和 3/15/1 GiB 计时，按新峰值复算 MFU，再决定 S3 或 S4。
- **FFTC2CFwdOp**　在官方环境验证 10 例（先 fnet-512-complex64、scientific-1m-complex128），确认 complex128 回退路径，再做 3/15/1 GiB 计时；若仍远低于目标按计划转 OpenTileIR。
- **FusedTopKFwdOp**　先在官方环境验证 17 例中代表用例 kimi-k2-t4096-bfloat16 与 ds-v3-grouped-t1-bfloat16，并按 3/15/1 GiB 协议计时；若主机地板主导则按计划转 OpenTileIR。
- **GDNFwdOp**　先按官方冻结清单跑 decode-b1-bfloat16、prefill-4k-float16、varlen-4x1k-bfloat16 的 --verify-only，再按 3/15/1 GiB 协议测这 3 例；其余 278 例逐批补测或标未测原因。
- **GLAChunkFwdOp**　在官方环境验证 train-2k-float16 与 train-16k-float16 等 8 例，再按 3/15/1 GiB 协议计时；确认 roofline 差距后按计划转 OpenTileIR。
- **MHCPreFwdOp**　在官方环境验证 hidden-1280、hidden-1920、hidden-2560 三例并做 3/15/1 GiB 计时；确认 launch 地板后按路线切换计划转 OpenTileIR。
- **MoEPrePermuteFwdOp**　在官方环境验证 7 例中的 decode-t32-bfloat16、prefill-t512-bfloat16、ds-v3-ep8-t100-float16，并按 3/15/1 GiB 计时；重点区分设备时间与 host 派发。
- **NSATopKVarlenFwdOp**　在官方环境验证 10 例并先计时 prefill-long-context-bfloat16、prefill-8x1k-bfloat16；确认新口径差距后按计划转 OpenTileIR。
- **SSDChunkScanFwdOp**　在官方环境验证 4 例（mamba2-780m-bfloat16、mamba2-2p7b-bfloat16、mamba2-1p3b-float16 等）并按 3/15/1 GiB 计时；确认新口径后按计划转 OpenTileIR。
- **SamplingFromProbsFwdOp**　在合规 950PR 环境用官方 runner 对 7 例（先 llama-8b-b256、llama-8b-b1、ds-v3-b17）做 --verify-only 和 3/15/1 GiB 计时，按新峰值 1.6 TB/s 复算 MBU 后定 S3/S4。
- **CausalConv1dUpdateFwdOp**　1) 写回是唯一瓶颈：等 OpenTileAS 提供 [C,3] 紧凑 vstore（或 reshape 形状传播开关）后重测；2) 若 compile_mode=simt 修好 stride≠1 与 f32→bf16 cvt，改纯 SIMT VF 路线（对照 IR 68–95%）；3) 保持 S3，4 例均值 ≥90 才考虑 S4；4) D 无候选因子回退 1D stride-3；5) 是否回退 IR 路线由 lead/用户定（61.286% → 6.453%）。
- **GQAPagedFwdOp**　1) qwen rope 8–9ms：interleaved 的 cos/sin 按列 gather 疑似标量化（改 1D join/reshape 或全宽表）；PS=48 的 pad+反量化合并为 2D 预处理；2) p16 0.24×/p64 0.75×：多页合并受 stride-2 列加载 miscompile、逐行页表→gather、reshape/split/cat 限制，需上游修；3) prefill 的 N 合并与 rope-prefill（0.19×）K 旋转外提；4) split-KV；5) FP8 prefill fp16 0.45×、FP8 p16 0.56×；6) 与 IR 同卡同协议 A/B（需先修 registry 重复注册）。
- **GQAVarlenFwdOp**　1) interleaved RoPE 预旋转 4 例 0.33–0.35%（42×/26×）：移位读被 scalarize，需 affine 指针偏移/edge guard 或编译器支持 stride-2 load→dot；2) fp8 1.4–2.5×：3 个 dequant 预 pass，可融合或用原生 fp8 载入；3) rope neox 1.96–2.79×、partial 3 个 dot；4) q-lt-kv/long-w1024 1.4–1.7×：tile/grid 与按 offset 自适应 BM/BN；5) 距 80% 目标远，先追平 IR 再谈结构优化。
- **MLAKVCacheWriteFwdOp**　1) 锁频/独占 950PR 按官方 3/15 协议复测 6 例；2) 若 OpenTileAS 支持 SIMT VF 或低开销 f32→E4M3 转换，优先攻 fp8-rope（27.1µs vs IR 11.9µs）；3) 576 宽 cache 行尝试单次 tile 写或可向量化 slot 地址；4) interleaved 3-kernel 在 N 小时合并/回退；5) decode/kimi/odd 已近 launch 地板，S4 门槛需项目组评估。
- **MLAPagedFwdOp**　1) 上游支持 fp8→bf16 向量转换进 L1 或 fp8 dot（kimi 12.4→30%+）；2) 修 split-KV 的跨核 sync 校验（ragged 10.4→约 20%）；3) 给跨核 event 槽位或自动跨迭代重叠，解锁手写 1-tile-lag（4 大例 33→36-38%）；4) 锁频窗口复测；5) 共享 FP8 参考两处修复由 lead 推。本代工具链 80% 不可达。
- **MergeAttentionStatesFwdOp**　在锁频/独占窗口复测正式协议并补同窗 A/B/A；把同一测量/打包配方复用到另外 4 个算子，重点观察 qwen3-235b-dcp-bfloat16 的固定开销与窗口噪声。
- **NSAVarlenFwdOp**　1) 让上游修“标量块号+affine tile”codegen（循环外/static 会 AICORE 崩或静默算错，仅运行时 tl.range(num_stages=2) 正确），解锁 SEL=1 特化与外层 token 流水（未修正的 SEL=1 版 0.207ms，约 MBU 10.8%）；2) ragged（H_kv=2、D=128、SEL=8）仅 2048 token-kv 任务，考虑 split/合并；3) AIC↔AIV 跨迭代流水与小 dot 握手（4x2k AIC scalar 78.6%，per-token 3.4µs vs IR 0.47µs）；4) 4x2k/2x4k/ragged 需 1.7–3.2× 才追平 IR，0.47× 距 50% 目标仍远；5) 锁频窗口复测。
- **PagedKVCacheGatherFwdOp**　1) 独占/锁频窗口按 ascend950-profiler-locked-v1 复测 7 例并做 V3/V4 同窗 A/B/A；2) 共享 tree 补 torch_npu float8 的参考/输入保持分支（本轮本地驱动 uint8 位视图绕过，Exact 0/0 不放松）；3) 共享 kernels/ascend/__init__.py 的 V3/V4 门按 lead 要求单独 PR；4) mla-small/unaligned 已贴发射地板，不再追分，补测非连续 dst 与非 32B 对齐 row_width。
- **SelectiveScanFwdOp**　1) 干净/锁频窗口重测 9 例（最好 locked-v1），替换采用轮；2) mamba-130m-no-gate-float32（0.20×，24 program）与 mamba-1.4b-prefill-bfloat16：N 维拆 2–4 个 program + fp32 y 部分和 workspace + 二次归约，预估 130m 2.3→6%、1.4b 4.4→7%；3) 减少每 token 的 VF 数/同步 flag（后端融合策略不可控，试表达式合并与 ns/lu 组合）；4) 补通用 masked fallback、非 2 幂 N、fp16/fp32 官方 verify；5) 回退：恢复 runs/backup-selscan-ir-20261230 后重跑 --seal。
- **TopKSelectFwdOp**　stage3 整个 hi16 radix 收进 1 个 SimdVF（本轮实测上界仅 ~0.08ms/1.2%，且需先证 SimdVF 内标量分支包向量循环语义）；跨行 overlap 需手工双缓冲/异步 DMA；锁频 ascend950-profiler-locked-v1；补退化分布窗口测试；公共 PR 带 8 个 kernel 文件 + 共享 attention/__init__.py 接线 + 共享 kernels/ascend/__init__.py 门。
- **AddFwdOp**　保持当前实现；共享卡复测存在个别样本外部抖动，等待维护者按正式锁频协议复测 12 例并核对环境与源码指纹。
- **CausalConv1dFwdOp**　保持当前实现；4K 用例仍低于 90%，整体余量较小，等待维护者按正式锁频协议复测 5 例并核对环境与源码指纹。
- **DSAPagedFwdOp**　按新仓官方 runner 对 3 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；重点核对 ds-v32-tp2-1k、ds-v32-32k、ds-v32-mtp-128k，后续再评估多 head 复用、split-KV 与 Cube 路径。
- **DeltaNetChunkBwdOp**　在合规 950PR 用官方 runner 的 implementation-factory 对 9 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl；后续评估 tl.dot Cube 路径并减少 13 个 kernel 的启动与中间缓冲开销。
- **GLARecurrentFwdOp**　按官方 runner 对 8 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl，并与现有 AscendNPU-IR 81.386% MBU 对照确认 OpenTileIR 是否更优，再决定后续优化。
- **MHADecodePagedWithKVCacheFwdOp**　按官方 runner 对 7 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl；重点检查 opt-1.3b-b1-float16、opt-1.3b-b16-float16、serving-kv1k-float16，再评估 split 参数与 head-block 组合。
- **MHCPostFwdOp**　按官方 runner 对 hidden-1280、hidden-1920、hidden-2560 复验与计时并补齐 environment.json/results.jsonl；后续确认 launch 地板并复核 BLOCK 选择，不把本地共享卡噪声当作稳定收益。
- **MoEExpertMLPFwdOp**　保持当前实现；prefill 用例仍低于 90%，整体余量 0.87 个百分点，等待维护者按正式锁频协议复测 11 例并核对环境与源码指纹。
- **SSDStatePassingFwdOp**　按官方 runner 对 6 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；与现有 AscendNPU-IR 63.449% MBU 同口径对比，再评估 chunk 串行限制与 90% 目标差距。
- **TopPMaskFwdOp**　按官方 runner 对 9 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；后续减少 BITS 次整行扫描，重点测 llama-8b-b256-bfloat16 与 qwen3-235b-b128-bfloat16。
- **FP8LightningIndexerFwdOp**　分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略。
- **GQADenseBwdOp**　按团队指定版本复测并补齐其余用例。先对短序列拆分计时，尝试融合分数重算和梯度计算，减少 S、dP、P 和 dS 的全局内存读写，再覆盖长序列和 MHA。
- **MLADecodeWithKVCacheFwdOp**　按团队指定版本复测并补齐其余用例。单请求优先评估沿 KV 序列切分并合并局部 softmax 统计量，批量场景优先消除 K 的拼接和 V 的连续化拷贝。
- **MinPMaskFwdOp**　固定词表与 dtype，对照不同分片数的最大值归约和同步时间，复核阈值附近与负无穷输出。
- **NSACompressedVarlenFwdOp**　用等长和变长请求对照各核任务数、尾块占用及归一化耗时，复核空行与跨请求边界。
- **SSDChunkStateFwdOp**　固定头数与数据类型，对照有无 seq_idx 的搬运和掩码耗时，核对 96 头边界和未对齐输入。
- **ChainSpeculativeSamplingFwdOp**　按新仓官方 7 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **EngramDecodeFwdOp**　按新仓官方 3 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **MLADenseBwdOp**　按新仓官方 5 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **MLAVarlenBwdOp**　按新仓官方 4 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **MoEGroupedGemmFP8FwdOp**　1) 与编译器侧确认 extract_slice UB PlanMemory（totalAligned 5.1e5-8.4e5 > 253952）与 permute/l2 cache hint 能力，解锁 e8 的 BN512/BK256 行段与 A 复用以打开 90% 空间；2) qwen-b256-down 真 BK256（1536%256==0）与 ds-b256 单分支 BM8+Split-M；3) qwen-b256-up/b64 用显式 per-core 负载均衡调度。
- **MoEPermuteAlignFwdOp**　按新仓官方 12 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。
- **RoPEFwdOp**　请维护者确认 RoPE 官方 7 例（尤其 5 个小用例）的字节数/目标口径是否可达 90%；继续优化 interleaved-2d staged 内核向 neox-2d 快路径与纯拷贝地板（约 22.9µs）收敛。
- **SSDChunkCouplingFwdOp**　请维护者评审合并；后续在具备站点 clock-config 与 host guard 的机器按正式锁频协议复测三例，并补 GPU 参考对照。
- **SharedExpertMLPFwdOp**　用 shared-r11 标签核对六例 Verify，再与默认实现同卡对照，按六例等权平均 MBU 判定。
- **DeltaNetFwdOp**　受阻于距目标差 52.906 个百分点。预填充 12 例平均 MBU 14.597%，全融合增加递推依赖。FLA 16 行参考配置待确认。 确认预填充参考分块口径。后续在 OpenTileIR 保留 W/U 并行准备，先对照只在扫描内计算 Att 的 16K 版本。
- **FP8QuantPerTokenGroupFwdOp**　受阻于距 90% 差 61.2225 个百分点。三种极简路径逐例取最快均值仅折算 32.5355%。已测分块和调度不足以弥合差距，详见经验中的瓶颈分析。 本阶段收尾。若有新的分发或写回路径，先在 3072×128 两种精度上做冷缓存等读写量对照，再验证 8192 FP16 并独立全测五例。
- **FusedMoESharedExpertFwdOp**　复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件。
- **GLAFwdOp**　先验证解码及非整块的预填充，再逐例核对 12 个输出集合。
- **GQADenseFwdOp**　先验证 prefill-scaled-float8_e4m3fn-float16 的输出类型，再测解码与预填充两条路径。
- **IndexedExpertMLPFwdOp**　在锁频、独占条件下复测八例，核对 Qwen3 t32 两种精度的波动、活跃专家数和路由统计路径。
- **MLAVarlenFwdOp**　分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例。
- **Mamba2FwdOp**　受阻于局部状态优化未形成足够收益；并行仿射双字段Scan被当前OpenTileAS单输入单输出限制阻塞。round2组合仍待稳定窗口复核，正式验收证据未齐。 稳定窗口复核round2组合的均值长尾与回退；后端tuple-scan解锁需单独评估授权；按统一口径补正式验收（全量pytest、GPU参考三轮compare_three、独占锁频）。当前转交TopKTopPMaskFwdOp。
- **SSDRecurrentFwdOp**　在锁频、独占条件下重测四例，核对每轮状态重置、两例 1p3b 的波动及 2p7b 的声明流量。
- **TopKTopPMaskFwdOp**　受阻于距 90% 还差 38.852 个百分点。两个单行与 B17 用例的纯读写 MBU 仅 14.33%、28.21%、68.85%。待核对小批量验收口径，未完成锁频独占复验。 在指定环境复核纯读写与完整算子，请项目方确认小批量的评价方式。后续优先验证 B17 混合 k 的分组选择，再独立复测全量。
- **DeltaNetChunkFwdOp**　1) 修 OpenTileAS 寄存器 loop-carried state 喂回 dot 的误编译（chunk1 起错，o max 0.18；num_stages=1 无效、multibuffer=False 挂死），当前让 h 走 S 全局内存；2) 放宽跨核 event 槽位（10-dot Neumann 展开 events=52 编译失败）；3) chunk 并行扫描/三角逆分块/去 S 往返以提速（scan 仅 16/32 task、串行）；4) 90% 目标远未达，先等编译器修复；5) 锁频窗口复测。
- **DeltaNetRecurrentFwdOp**　受阻于小批量 5 例耗时 3.5～5.8 微秒受启动固定开销限制；b8 大形状约 67%～75% MBU；与旧 AscendNPU-IR 路线 56.66% 仍有差距。 集中优化 b8 大形状状态矩阵搬运效率，目标把平均 MBU 提升到旧路线 56.66% 以上；改动需在 8 例全量同时核对延迟与 MBU。
- **EngramGateConvBwdOp**　受阻于4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 8.47% 距 90% 极远，MFU 不足 1%。 向项目方说明小形状结构上限并确认豁免/调整目标；若继续优化需换 OpenTileIR 单核降低启动开销。
- **EngramGateConvFwdOp**　受阻于4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 6.98% 距 90% 极远，MFU 不足 1%。 向项目方说明小形状结构上限并确认豁免/调整目标；若继续优化需换 OpenTileIR 单核降低启动开销。
- **GLAChunkBwdOp**　比较减少门控中间量写回与保留梯度融合的方案，先在 16K 双类型检查 dQ、dK、dV、dG 和总耗时，再回归 8 例。
- **GQABwdOp**　受阻于长序列为计算受限，平均带宽指标受算力上限限制；特例 bf16 用 fp16 库路径后有输入/输出转换开销；默认成绩含公开融合注意力反向库路径。 在强制 OpenTileIR 内核路径减少因果对角块浪费与向量作用域，并评估把库快路径扩展到更多形状；每项用 llama-8b-short-mha-bfloat16 做精度门禁。
- **GQADenseWithLSEFwdOp**　受阻于6 例平均 MFU 66.29% 低于 80%：短例约 48% 拉低平均，长例约 75%～76%；回退路径未优化，其他形状未验证。 优先降低短例固定开销与长例 tile 利用率差距，评估按形状调优公开注意力接口或 OpenTileIR 方案；保持 6 例全部输出通过门槛。
- **GemmFwdOp**　受阻于平均 MBU 56.99% 低于 90%；大预填为算力受限，小形状受分块/尾块限制；部分形状使用公开库快路径，全 OpenTileIR 路径约 45% MBU。 优先优化 prefill-qkv-a 的 N=2112 尾块并行度和 square-1k 非转置小分块流水，并继续核对混合库路径与全 OpenTileIR 路径差距。
- **HadamardTransformFwdOp**　保持当前实现；等待维护者确认 L2 口径并按正式锁频协议复测 7 例。
- **MoEGroupedGemmFwdOp**　保持当前实现；等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。
- **MoEPostPermuteFwdOp**　受阻于9 例中 5 个小用例声明字节仅 25～37 KB，约 2 微秒启动固定开销使单例 MBU 不足 1%；ds-v3-ep8-t100 约 75%，平均 90% 在现有用例下不可达。 重点优化 ds-v3-ep8-t100 两例隐藏维分块与权重预取，降低 prefill-t512 固定开销；以两例延迟下降且 9 例平均 MBU 提升为保留标准。
- **PagedKVCacheWriteFwdOp**　受阻于平均 MBU 48.40% 低于 90%：4 个 16-bit 小用例受启动地板限制，FP8 两例受向量转换限制；7 例中 5 例计算量为零，MFU 不可作为目标。 在锁频独占 950PR 上按官方 3/15 协议复测 7 例；继续评估 FP8 两例向量转换与小用例启动地板，必要时按项目方结构上限说明申请豁免。
- **RMSNormFwdOp**　保持当前实现；等待维护者按正式锁频协议复测全部 34 例并核对环境与源码指纹。
- **TopKMaskFwdOp**　受阻于没有硬件直方图原语，需多次整行统计，平均 MBU 仍低；混合 k 大值行回退整范围二分决定 gpt2/deepseek 延迟；批量较大用例已快于 torch.topk 加掩码。 优先在 OpenTileIR 侧寻找分桶/计数原语替代每行多遍整行扫描，并把混合大 k 行改为自适应分桶；以 b256/qwen 逐位正确且平均 MBU 超过 15% 为门槛。
- **AmaxFwdOp**　受阻于两个 4 MiB 短例仍限制平均 MBU，连续版距目标差 12.137 个百分点。非连续输出的验收资格仍待确认。 先确认输出布局和连续化计时要求。暂停常规微调。有新读取或低开销合并机制后，再复测两短例与五例正反序。
- **FusedMoEExpertsFwdOp**　重点复核预填充及非均匀路由，补齐正式计时条件。
- **FusedMoEFwdOp**　优先在满足验收条件的环境复核临界成绩。

## 尚未按新流程提交

原登记人来自历史交付清单。新负责人以实际提交为准。

| 原登记人 | 算子与用例清单 | 主指标 | 目标 | 用例数 |
|---|---|---|---:|---:|
| liqianrui | [Conv2dFwdOp](operators/Conv2dFwdOp.md) | MFU | 80% | 31 |
| liqianrui | [KDAFwdOp](operators/KDAFwdOp.md) | MBU | 90% | 28 |
| liqianrui | [SSDChunkCumsumFwdOp](operators/SSDChunkCumsumFwdOp.md) | MBU | 90% | 5 |

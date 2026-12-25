# 75 个算子的提交范围与目标

[最新进度与逐例报告](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md) · [组员入门](quickstart.md) · [分阶段规则](stages.md) · [Agent 任务卡](agent-task.md)

原登记人用于查历史交付。接手后使用本人署名，未重新提交的项目单独列示。点击算子可查看该算子的冻结用例、逐例实测与经验。用 `python -B scripts/stages/check.py AddFwdOp --describe` 查参数、输出和种子。

## 口径

- 新提交覆盖 **75 项、1,060 例**。主指标按团队进度表的类型栏登记。65 项访存型看 MBU，10 项计算型看 MFU。分类线按原交付清单的 `category` 和[门槛配置](../acceptance/mfu_targets.json)独立确定。成绩为同版本完整用例的主指标等权均值，按未舍入值判断是否达到目标。
- 历史交付的 804 条记录是另一份快照。它可能只列部分用例，或使用不同分组、接口和数据类型。新流程不把旧成绩自动填进新用例。以 950PR 开发证据申请 S4，正式验收与豁免另行确认。
- 两项历史差异保留原记录。`SharedExpertMLPFwdOp` 有小批量解码和大批量预填充，历史曾按 MFU 报送，当前按访存型 MBU 90% 统计。`FP8LightningIndexerFwdOp` 历史进度与原清单的判定不一致，当前按计算型 MFU 90% 统计。若正式要求变动，由维护者更新规则并记录版本。

## 用例来源

[冻结清单](../../scripts/stages/cases.json)通过[生成脚本](../../scripts/stages/build_cases.py)展开。71 项直接使用 [TileOPs-ascend950](../../TileOPs-ascend950/src/tileops/manifest/spec/) 同名定义。以下四项在表中使用交付名。

- `DSADenseFwdOp` 使用注册名 `DSADecodeWithKVCacheFwdOp` 的 17 例。`FP8QuantPerTokenGroupFwdOp` 使用 `FP8QuantFwdOp` 的 5 例。两项的输入种子均按运行时注册名生成。
- `MLADenseBwdOp` 和 `MLAVarlenBwdOp` 在该版昇腾清单缺少同名入口。开发阶段采用仓内 [TileOPs 参考](../../TileOPs/src/tileops/manifest/spec/) 的 5 例和 4 例。清单可用不代表后端已注册，可先提交迁移进度，正式验收需确认对应接口。
- `FusedMoESharedExpertFwdOp` 的 23 例按实测活跃专家数复算流量，不能为空或用下界代替。详见[测量格式](stages.md)。

## 算子清单

| 算子 | 原登记人 | 主指标 | 目标 | 用例 |
|---|---|---|---:|---:|
| [AddFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/AddFwdOp.md) | guoyihua | MBU | 90% | 12 |
| [AmaxFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/AmaxFwdOp.md) | wangyikang | MBU | 90% | 5 |
| [CausalConv1dFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/CausalConv1dFwdOp.md) | guoyihua | MBU | 90% | 5 |
| [CausalConv1dUpdateFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/CausalConv1dUpdateFwdOp.md) | fanfangfei | MBU | 90% | 4 |
| [ChainSpeculativeSamplingFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/ChainSpeculativeSamplingFwdOp.md) | lvpanhao | MBU | 90% | 7 |
| [Conv2dFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/Conv2dFwdOp.md) | liqianrui | MFU | 80% | 31 |
| [DSADenseFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DSADenseFwdOp.md) | duanyingjun | MFU | 50% | 17 |
| [DSAPagedFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DSAPagedFwdOp.md) | guoyihua | MBU | 90% | 3 |
| [DeltaNetChunkBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DeltaNetChunkBwdOp.md) | guoyihua | MBU | 90% | 9 |
| [DeltaNetChunkFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DeltaNetChunkFwdOp.md) | fanfangfei | MBU | 90% | 9 |
| [DeltaNetFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DeltaNetFwdOp.md) | lihang | MBU | 90% | 18 |
| [DeltaNetRecurrentFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/DeltaNetRecurrentFwdOp.md) | wangyikang | MBU | 90% | 8 |
| [EngramDecodeFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/EngramDecodeFwdOp.md) | lvpanhao | MBU | 90% | 3 |
| [EngramGateConvBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/EngramGateConvBwdOp.md) | lvpanhao | MBU | 80% | 4 |
| [EngramGateConvFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/EngramGateConvFwdOp.md) | lvpanhao | MBU | 80% | 4 |
| [FFTC2CFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FFTC2CFwdOp.md) | duanyingjun | MBU | 90% | 10 |
| [FP8LightningIndexerFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FP8LightningIndexerFwdOp.md) | liqianrui | MFU | 90% | 18 |
| [FP8QuantPerTokenGroupFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FP8QuantPerTokenGroupFwdOp.md) | lihang | MBU | 90% | 5 |
| [FusedMoEExpertsFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FusedMoEExpertsFwdOp.md) | wangyikang | MBU | 90% | 11 |
| [FusedMoEFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FusedMoEFwdOp.md) | wangyikang | MBU | 90% | 12 |
| [FusedMoESharedExpertFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FusedMoESharedExpertFwdOp.md) | lihang | MBU | 90% | 23 |
| [FusedTopKFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/FusedTopKFwdOp.md) | duanyingjun | MBU | 90% | 17 |
| [GDNFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GDNFwdOp.md) | duanyingjun | MFU | 80% | 278 |
| [GLAChunkBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GLAChunkBwdOp.md) | wangyikang | MBU | 90% | 8 |
| [GLAChunkFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GLAChunkFwdOp.md) | duanyingjun | MFU | 80% | 8 |
| [GLAFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GLAFwdOp.md) | lihang | MBU | 90% | 12 |
| [GLARecurrentFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GLARecurrentFwdOp.md) | guoyihua | MBU | 90% | 8 |
| [GQABwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQABwdOp.md) | wangyikang | MBU | 90% | 16 |
| [GQADenseBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQADenseBwdOp.md) | liqianrui | MFU | 90% | 16 |
| [GQADenseFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQADenseFwdOp.md) | lihang | MBU | 90% | 29 |
| [GQADenseWithLSEFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQADenseWithLSEFwdOp.md) | duanyingjun | MFU | 80% | 6 |
| [GQAPagedFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQAPagedFwdOp.md) | fanfangfei | MBU | 80% | 36 |
| [GQAVarlenFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GQAVarlenFwdOp.md) | fanfangfei | MBU | 80% | 39 |
| [GemmFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/GemmFwdOp.md) | wangyikang | MBU | 90% | 20 |
| [HadamardTransformFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/HadamardTransformFwdOp.md) | wangyikang | MBU | 90% | 7 |
| [IndexedExpertMLPFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/IndexedExpertMLPFwdOp.md) | lihang | MBU | 90% | 8 |
| [KDAFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/KDAFwdOp.md) | liqianrui | MBU | 90% | 28 |
| [MHADecodePagedWithKVCacheFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MHADecodePagedWithKVCacheFwdOp.md) | guoyihua | MBU | 90% | 7 |
| [MHCPostFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MHCPostFwdOp.md) | guoyihua | MBU | 90% | 3 |
| [MHCPreFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MHCPreFwdOp.md) | duanyingjun | MBU | 90% | 3 |
| [MLADecodeWithKVCacheFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLADecodeWithKVCacheFwdOp.md) | liqianrui | MFU | 90% | 26 |
| [MLADenseBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLADenseBwdOp.md) | lvpanhao | MBU | 90% | 5 |
| [MLAKVCacheWriteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLAKVCacheWriteFwdOp.md) | fanfangfei | MBU | 90% | 6 |
| [MLAPagedFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLAPagedFwdOp.md) | fanfangfei | MFU | 80% | 6 |
| [MLAVarlenBwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLAVarlenBwdOp.md) | lvpanhao | MBU | 90% | 4 |
| [MLAVarlenFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MLAVarlenFwdOp.md) | lihang | MBU | 90% | 4 |
| [Mamba2FwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/Mamba2FwdOp.md) | fanfangfei | MBU | 90% | 8 |
| [MergeAttentionStatesFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MergeAttentionStatesFwdOp.md) | fanfangfei | MBU | 90% | 5 |
| [MinPMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MinPMaskFwdOp.md) | liqianrui | MBU | 90% | 8 |
| [MoEExpertMLPFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEExpertMLPFwdOp.md) | guoyihua | MBU | 90% | 11 |
| [MoEGroupedGemmFP8FwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEGroupedGemmFP8FwdOp.md) | liqianrui | MBU | 90% | 14 |
| [MoEGroupedGemmFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEGroupedGemmFwdOp.md) | wangyikang | MBU | 90% | 17 |
| [MoEPermuteAlignFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEPermuteAlignFwdOp.md) | lvpanhao | MBU | 90% | 12 |
| [MoEPostPermuteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEPostPermuteFwdOp.md) | lihang | MBU | 90% | 9 |
| [MoEPrePermuteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/MoEPrePermuteFwdOp.md) | duanyingjun | MBU | 90% | 7 |
| [NSACompressedVarlenFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/NSACompressedVarlenFwdOp.md) | liqianrui | MBU | 90% | 3 |
| [NSATopKVarlenFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/NSATopKVarlenFwdOp.md) | duanyingjun | MBU | 90% | 10 |
| [NSAVarlenFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/NSAVarlenFwdOp.md) | fanfangfei | MBU | 50% | 4 |
| [PagedKVCacheGatherFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/PagedKVCacheGatherFwdOp.md) | guoyihua | MBU | 90% | 7 |
| [PagedKVCacheWriteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/PagedKVCacheWriteFwdOp.md) | lvpanhao | MBU | 90% | 7 |
| [RMSNormFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/RMSNormFwdOp.md) | wangyikang | MBU | 90% | 34 |
| [RoPEFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/RoPEFwdOp.md) | lvpanhao | MBU | 90% | 7 |
| [SSDChunkCouplingFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDChunkCouplingFwdOp.md) | lvpanhao | MBU | 90% | 3 |
| [SSDChunkCumsumFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDChunkCumsumFwdOp.md) | liqianrui | MBU | 90% | 5 |
| [SSDChunkScanFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDChunkScanFwdOp.md) | duanyingjun | MFU | 80% | 4 |
| [SSDChunkStateFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDChunkStateFwdOp.md) | liqianrui | MBU | 90% | 6 |
| [SSDRecurrentFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDRecurrentFwdOp.md) | lihang | MBU | 90% | 4 |
| [SSDStatePassingFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SSDStatePassingFwdOp.md) | guoyihua | MBU | 90% | 6 |
| [SamplingFromProbsFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SamplingFromProbsFwdOp.md) | duanyingjun | MBU | 90% | 7 |
| [SelectiveScanFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SelectiveScanFwdOp.md) | fanfangfei | MBU | 90% | 9 |
| [SharedExpertMLPFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/SharedExpertMLPFwdOp.md) | lvpanhao | MBU | 90% | 6 |
| [TopKMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/TopKMaskFwdOp.md) | lihang | MBU | 90% | 9 |
| [TopKSelectFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/TopKSelectFwdOp.md) | fanfangfei | MBU | 50% | 3 |
| [TopKTopPMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/TopKTopPMaskFwdOp.md) | lihang | MBU | 90% | 8 |
| [TopPMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/TopPMaskFwdOp.md) | guoyihua | MBU | 90% | 9 |

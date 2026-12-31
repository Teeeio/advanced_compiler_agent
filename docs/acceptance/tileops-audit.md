# 75 项精度判定来源

[复测步骤](tileops.md) · [团队执行口径](README.md) · [源文件摘要与方法登记](../../scripts/stages/tileops_rules.json)

本表记录原生比较器来源及其用例库存。正式验收范围以团队当前 `--describe` 和 `acceptance.py --template` 为准。点击方法名可定位原代码。

| 来源 | 算子 | 用例 | 用途 |
|---|---:|---:|---|
| [ascend950 固定提交](https://github.com/yyttt6/TileOPs/tree/2362d1e9d7f48407867bd2463b0bbfee3ab2c023) | 71 | 1,029 | 主表。DSADenseFwdOp、FP8QuantPerTokenGroupFwdOp 使用表中所列别名 |
| [仓内 TileOPs-ascend950](../../TileOPs-ascend950/) | 2 | 22 | 补 GQADenseBwdOp、GQADenseWithLSEFwdOp 的定义 |
| [仓内 TileOPs](../../TileOPs/) | 2 | 9 | 补 MLADenseBwdOp、MLAVarlenBwdOp 的 GPU 参考定义。另需核实 950PR 实现与设备结果 |

## 读表

- 数值比较 `exact` 共 454 例。逐输出按 dtype、该用例的容差与附加约束执行，允许原生容差内的误差。
- 专用比较 `custom` 共 597 例。MinP 要核对保留值，TopK 允许合法并列，FP8LightningIndexer 还要检查非有限值位置和归一化误差。两项随机采样的 14 例还要执行原生分布检查。
- 部分对照 `partial` 共 9 例。DeltaNetChunkFwdOp 的 6 个输出只覆盖 `o`。`S, Aw, Au, w, u` 缺对照，整项待补。禁止以首个输出通过代替其余输出。
- MLAKVCacheWriteFwdOp 按 `positions` 是否存在选用比较器。GQADenseFwdOp 按是否传入 `q_scale` 或 `rope_cos` 区分 Prefill 与 Decode。所有方法都从当前用例的 workload 获取。

## 逐项核对

| 算子 | 例数 | 原生判定 | 来源 | verification 定义 |
|---|---:|---|---|---|
| AddFwdOp | 12 | 数值 | 2362d1e | [ElementwiseWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/elementwise.py#L456) |
| AmaxFwdOp | 5 | 数值 | 2362d1e | [ReductionCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/reduction.py#L151) |
| CausalConv1dFwdOp | 5 | 数值 | 2362d1e | [WorkloadBase](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/workload_base.py#L43) |
| CausalConv1dUpdateFwdOp | 4 | 数值 | 2362d1e | [WorkloadBase](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/workload_base.py#L43) |
| ChainSpeculativeSamplingFwdOp | 7 | 专用 + 分布 | 2362d1e | [ChainSpeculativeSamplingWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L285) |
| Conv2dFwdOp | 31 | 数值 | 2362d1e | [Conv2dWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/convolution.py#L174) |
| DSADenseFwdOp → DSADecodeWithKVCacheFwdOp | 17 | 数值 | 2362d1e | [DSADecodeWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/dsa.py#L126) |
| DSAPagedFwdOp | 3 | 专用 | 2362d1e | [DSAPagedCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/dsa.py#L236) |
| DeltaNetChunkBwdOp | 9 | 数值 | 2362d1e | [DeltaNetChunkwiseCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/deltanet.py#L339) |
| DeltaNetChunkFwdOp | 9 | 部分 · 待补 | 2362d1e | [DeltaNetChunkwiseCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/deltanet.py#L339) |
| DeltaNetFwdOp | 18 | 专用 | 2362d1e | [DeltaNetFwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/deltanet.py#L378) |
| DeltaNetRecurrentFwdOp | 8 | 数值 | 2362d1e | [DeltaNetDecodeCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/deltanet.py#L314) |
| EngramDecodeFwdOp | 3 | 数值 | 2362d1e | [EngramDecodeWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sequence_modeling/engram.py#L164) |
| EngramGateConvBwdOp | 4 | 数值 | 2362d1e | [EngramGateConvBwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sequence_modeling/engram.py#L101) |
| EngramGateConvFwdOp | 4 | 数值 | 2362d1e | [EngramGateConvFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sequence_modeling/engram.py#L41) |
| FFTC2CFwdOp | 10 | 数值 | 2362d1e | [FFTWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/fft.py#L20) |
| FP8LightningIndexerFwdOp | 18 | 专用 | 2362d1e | [FP8LightningIndexerWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/fp8_lightning_indexer.py#L234) |
| FP8QuantPerTokenGroupFwdOp → FP8QuantFwdOp | 5 | 专用 | 2362d1e | [FP8QuantWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/quantization/fp8_quant.py#L51) |
| FusedMoEExpertsFwdOp | 11 | 专用 | 2362d1e | [MoEExpertsWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L553) |
| FusedMoEFwdOp | 12 | 专用 | 2362d1e | [FusedMoEWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L942) |
| FusedMoESharedExpertFwdOp | 23 | 专用 | 2362d1e | [FusedMoESharedExpertWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L986) |
| FusedTopKFwdOp | 17 | 专用 | 2362d1e | [FusedTopKWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L30) |
| GDNFwdOp | 278 | 专用 | 2362d1e | [GDNFwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/gdn.py#L215) |
| GLAChunkBwdOp | 8 | 专用 | 2362d1e | [GLAChunkwiseCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/gla.py#L308) |
| GLAChunkFwdOp | 8 | 专用 | 2362d1e | [GLAChunkwiseCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/gla.py#L308) |
| GLAFwdOp | 12 | 专用 | 2362d1e | [GLAFwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/gla.py#L334) |
| GLARecurrentFwdOp | 8 | 数值 | 2362d1e | [GLADecodeCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/gla.py#L281) |
| GQABwdOp | 16 | 数值 | 2362d1e | [GQABwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/gqa/bwd.py#L126) |
| GQADenseBwdOp | 16 | 数值 | TileOPs-ascend950 | [GQADenseBwdWorkload](../../TileOPs-ascend950/workloads/attention/gqa/dense_bwd.py#L67) |
| GQADenseFwdOp | 29 | 数值 | 2362d1e | [GQADenseDecodeWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/gqa/dense.py#L110) / [GQADensePrefillWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/gqa/dense.py#L241) |
| GQADenseWithLSEFwdOp | 6 | 数值 | TileOPs-ascend950 | [GQADenseWithLSECall](../../TileOPs-ascend950/workloads/attention/gqa/dense.py#L373) |
| GQAPagedFwdOp | 36 | 数值 | 2362d1e | [GQAPagedFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/gqa/paged.py#L223) |
| GQAVarlenFwdOp | 39 | 数值 | 2362d1e | [GQAVarlenFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/gqa/varlen.py#L236) |
| GemmFwdOp | 20 | 数值 | 2362d1e | [GemmWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/gemm.py#L80) |
| HadamardTransformFwdOp | 7 | 数值 | 2362d1e | [WorkloadBase](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/workload_base.py#L43) |
| IndexedExpertMLPFwdOp | 8 | 专用 | 2362d1e | [MoEExpertsWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L553) |
| KDAFwdOp | 28 | 专用 | 2362d1e | [KDAFwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/linear_attention/kda.py#L138) |
| MHADecodePagedWithKVCacheFwdOp | 7 | 专用 | 2362d1e | [MHADecodePagedWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/mha.py#L97) |
| MHCPostFwdOp | 3 | 数值 | 2362d1e | [MHCPostWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sequence_modeling/mhc.py#L105) |
| MHCPreFwdOp | 3 | 数值 | 2362d1e | [MHCPreWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sequence_modeling/mhc.py#L74) |
| MLADecodeWithKVCacheFwdOp | 26 | 数值 | 2362d1e | [MLADecodeWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/mla.py#L114) |
| MLADenseBwdOp | 5 | 数值 | TileOPs | [MLADenseBwdWorkload](../../TileOPs/workloads/attention/mla.py#L522) |
| MLAKVCacheWriteFwdOp | 6 | 数值 3 / 专用 3 | 2362d1e | [MLAKVCacheWriteWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/mla_cache_write.py#L172) |
| MLAPagedFwdOp | 6 | 专用 | 2362d1e | [MLAPagedWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/mla.py#L228) |
| MLAVarlenBwdOp | 4 | 数值 | TileOPs | [MLADenseBwdWorkload](../../TileOPs/workloads/attention/mla.py#L522) |
| MLAVarlenFwdOp | 4 | 专用 | 2362d1e | [MLAVarlenWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/mla.py#L358) |
| Mamba2FwdOp | 8 | 数值 | 2362d1e | [Mamba2FwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L969) |
| MergeAttentionStatesFwdOp | 5 | 数值 | 2362d1e | [MergeAttentionStatesWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/merge_states.py#L88) |
| MinPMaskFwdOp | 8 | 专用 | 2362d1e | [MinPMaskWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L184) |
| MoEExpertMLPFwdOp | 11 | 专用 | 2362d1e | [MoEExpertMLPWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L366) |
| MoEGroupedGemmFP8FwdOp | 14 | 专用 | 2362d1e | [MoEGroupedGemmFP8Workload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L313) |
| MoEGroupedGemmFwdOp | 17 | 专用 | 2362d1e | [MoEGroupedGemmWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L264) |
| MoEPermuteAlignFwdOp | 12 | 专用 | 2362d1e | [MoEPermuteAlignWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L86) |
| MoEPostPermuteFwdOp | 9 | 数值 | 2362d1e | [MoEPostPermuteWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L405) |
| MoEPrePermuteFwdOp | 7 | 专用 | 2362d1e | [MoEPrePermuteWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L148) |
| NSACompressedVarlenFwdOp | 3 | 数值 | 2362d1e | [NSACompressedFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/nsa.py#L283) |
| NSATopKVarlenFwdOp | 10 | 专用 | 2362d1e | [NSATopKWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/nsa.py#L396) |
| NSAVarlenFwdOp | 4 | 数值 | 2362d1e | [NSAFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/nsa.py#L201) |
| PagedKVCacheGatherFwdOp | 7 | 数值 | 2362d1e | [PagedKVCacheGatherWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/paged_cache_gather.py#L83) |
| PagedKVCacheWriteFwdOp | 7 | 数值 | 2362d1e | [PagedKVCacheWriteWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/paged_cache_write.py#L132) |
| RMSNormFwdOp | 34 | 数值 | 2362d1e | [NormCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/norm.py#L343) |
| RoPEFwdOp | 7 | 数值 | 2362d1e | [RoPECall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/rope.py#L336) |
| SSDChunkCouplingFwdOp | 3 | 数值 | 2362d1e | [SSDChunkCouplingFwdCall](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L776) |
| SSDChunkCumsumFwdOp | 5 | 数值 | 2362d1e | [WorkloadBase](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/workload_base.py#L43) |
| SSDChunkScanFwdOp | 4 | 数值 | 2362d1e | [SSDChunkScanFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L177) |
| SSDChunkStateFwdOp | 6 | 数值 | 2362d1e | [SSDChunkStateFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L326) |
| SSDRecurrentFwdOp | 4 | 数值 | 2362d1e | [SSDDecodeWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L425) |
| SSDStatePassingFwdOp | 6 | 数值 | 2362d1e | [SSDStatePassingFwdWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/mamba.py#L481) |
| SamplingFromProbsFwdOp | 7 | 专用 + 分布 | 2362d1e | [SamplingFromProbsWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L237) |
| SelectiveScanFwdOp | 9 | 数值 | 2362d1e | [WorkloadBase](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/workload_base.py#L43) |
| SharedExpertMLPFwdOp | 6 | 专用 | 2362d1e | [SharedExpertMLPWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/moe.py#L1013) |
| TopKMaskFwdOp | 9 | 专用 | 2362d1e | [TopKMaskWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L163) |
| TopKSelectFwdOp | 3 | 专用 | 2362d1e | [TopKSelectWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/attention/topk_select.py#L55) |
| TopKTopPMaskFwdOp | 8 | 专用 | 2362d1e | [TopKTopPMaskWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L220) |
| TopPMaskFwdOp | 9 | 专用 | 2362d1e | [TopPMaskWorkload](https://github.com/yyttt6/TileOPs/blob/2362d1e9d7f48407867bd2463b0bbfee3ab2c023/workloads/sampling.py#L206) |

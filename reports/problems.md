# 算子问题与共用优化建议

当前反馈 **116** 条 · 共性评估 **16** 组 · 在审 **4** 项 · 历史线索 **9** 条

[进度](README.md) · [提交示例](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/examples.md#问题反馈) · [评估规则](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/review.md) · [扫描记录](https://github.com/Teeeio/advanced_compiler_agent/actions/workflows/operator-problems.yml)

## 建议联合评估

同一路线至少两个不同算子报告同一主题已复现。先确认根因，未知原因、待验证与旧记录不计。

### OpenTileIR · 并行调度 · 9 个算子

DeltaNetChunkFwdOp [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192)、GLAChunkBwdOp [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186)、GQAPagedFwdOp [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、MLAPagedFwdOp [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、Mamba2FwdOp [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205)、MoEGroupedGemmFP8FwdOp [#208](https://github.com/Teeeio/advanced_compiler_agent/pull/208)、NSATopKVarlenFwdOp [#212](https://github.com/Teeeio/advanced_compiler_agent/pull/212)、NSAVarlenFwdOp [#214](https://github.com/Teeeio/advanced_compiler_agent/pull/214)、SelectiveScanFwdOp [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188)

算子 · 对比并行拆分、尾波与跨核等待

### OpenTileIR · 验收口径 · 9 个算子

CausalConv1dUpdateFwdOp [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、DeltaNetChunkFwdOp [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192)、GDNFwdOp [#216](https://github.com/Teeeio/advanced_compiler_agent/pull/216)、GQAPagedFwdOp [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、GQAVarlenFwdOp [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)、MLAPagedFwdOp [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、Mamba2FwdOp [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205)、PagedKVCacheWriteFwdOp [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194)、SelectiveScanFwdOp [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188)

项目组 · 核对指标、官方用例和计时边界

### AscendNPU-IR · 启动开销 · 7 个算子

Conv2dFwdOp [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226)、EngramGateConvBwdOp [#197](https://github.com/Teeeio/advanced_compiler_agent/pull/197)、EngramGateConvFwdOp [#196](https://github.com/Teeeio/advanced_compiler_agent/pull/196)、FFTC2CFwdOp [#231](https://github.com/Teeeio/advanced_compiler_agent/pull/231)、FusedTopKFwdOp [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221)、MoEPrePermuteFwdOp [#232](https://github.com/Teeeio/advanced_compiler_agent/pull/232)、RoPEFwdOp [#220](https://github.com/Teeeio/advanced_compiler_agent/pull/220)

算子 · 同卡测空内核和最小搬运，核对小用例预算

### OpenTileIR · 向量转换 · 7 个算子

CausalConv1dUpdateFwdOp [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、GQAPagedFwdOp [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、GQAVarlenFwdOp [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)、MLAKVCacheWriteFwdOp [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182)、MLAPagedFwdOp [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、PagedKVCacheWriteFwdOp [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194)、SelectiveScanFwdOp [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188)

编译器 · 核对向量宽度、转换指令与数值边界

### OpenTileIR · 计算受限 · 7 个算子

DeltaNetChunkFwdOp [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192)、GQADenseWithLSEFwdOp [#191](https://github.com/Teeeio/advanced_compiler_agent/pull/191)、GQAPagedFwdOp [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、MLAPagedFwdOp [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、MLAVarlenBwdOp [#215](https://github.com/Teeeio/advanced_compiler_agent/pull/215)、MLAVarlenFwdOp [#213](https://github.com/Teeeio/advanced_compiler_agent/pull/213)、SelectiveScanFwdOp [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188)

算子 · 核对计算量、访存量及性能上限

### AscendNPU-IR · 环境 · 5 个算子

Conv2dFwdOp [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226)、FP8LightningIndexerFwdOp [#181](https://github.com/Teeeio/advanced_compiler_agent/pull/181)、MinPMaskFwdOp [#178](https://github.com/Teeeio/advanced_compiler_agent/pull/178)、NSACompressedVarlenFwdOp [#179](https://github.com/Teeeio/advanced_compiler_agent/pull/179)、SSDChunkStateFwdOp [#180](https://github.com/Teeeio/advanced_compiler_agent/pull/180)

环境 · 核对设备、版本和最小复现

### OpenTileIR · 启动开销 · 5 个算子

EngramDecodeFwdOp [#211](https://github.com/Teeeio/advanced_compiler_agent/pull/211)、GQADenseWithLSEFwdOp [#191](https://github.com/Teeeio/advanced_compiler_agent/pull/191)、MHCPreFwdOp [#210](https://github.com/Teeeio/advanced_compiler_agent/pull/210)、MLAKVCacheWriteFwdOp [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182)、PagedKVCacheWriteFwdOp [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194)

算子 · 同卡测空内核和最小搬运，核对小用例预算

### OpenTileIR · 正确性 · 5 个算子

AmaxFwdOp [#224](https://github.com/Teeeio/advanced_compiler_agent/pull/224)、CausalConv1dUpdateFwdOp [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、DeltaNetChunkFwdOp [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192)、GLAChunkBwdOp [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186)、GQAVarlenFwdOp [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)

算子 · 保留失败输入，先对齐参考结果

### AscendNPU-IR · 计算受限 · 4 个算子

FFTC2CFwdOp [#231](https://github.com/Teeeio/advanced_compiler_agent/pull/231)、FusedTopKFwdOp [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221)、GLAChunkFwdOp [#233](https://github.com/Teeeio/advanced_compiler_agent/pull/233)、GQADenseWithLSEFwdOp [#217](https://github.com/Teeeio/advanced_compiler_agent/pull/217)

算子 · 核对计算量、访存量及性能上限

### OpenTileIR · 流水同步 · 4 个算子

DeltaNetChunkFwdOp [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192)、GQAPagedFwdOp [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、MLAPagedFwdOp [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、Mamba2FwdOp [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205)

编译器 · 对照同步指令与依赖，验证能否减少等待

### OpenTileIR · 环境 · 4 个算子

CausalConv1dUpdateFwdOp [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、GLAChunkBwdOp [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186)、MLADecodeWithKVCacheFwdOp [#177](https://github.com/Teeeio/advanced_compiler_agent/pull/177)、Mamba2FwdOp [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205)

环境 · 核对设备、版本和最小复现

### AscendNPU-IR · 并行调度 · 3 个算子

DeltaNetFwdOp [#174](https://github.com/Teeeio/advanced_compiler_agent/pull/174)、FusedTopKFwdOp [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221)、GLAChunkFwdOp [#233](https://github.com/Teeeio/advanced_compiler_agent/pull/233)

算子 · 对比并行拆分、尾波与跨核等待

### OpenTileIR · 整块搬运 · 3 个算子

ChainSpeculativeSamplingFwdOp [#157](https://github.com/Teeeio/advanced_compiler_agent/pull/157)、GQAVarlenFwdOp [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)、MLAKVCacheWriteFwdOp [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182)

编译器 · 对照地址步长和生成的 DMA 指令

### OpenTileIR · 片上容量 · 3 个算子

CausalConv1dUpdateFwdOp [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、GQAVarlenFwdOp [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)、MoEGroupedGemmFP8FwdOp [#208](https://github.com/Teeeio/advanced_compiler_agent/pull/208)

算子 · 核算工作区与分块大小，再核对分配结果

### AscendNPU-IR · 整块搬运 · 2 个算子

MoEPrePermuteFwdOp [#232](https://github.com/Teeeio/advanced_compiler_agent/pull/232)、TopKTopPMaskFwdOp [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153)

编译器 · 对照地址步长和生成的 DMA 指令

### AscendNPU-IR · 验收口径 · 2 个算子

EngramGateConvBwdOp [#197](https://github.com/Teeeio/advanced_compiler_agent/pull/197)、EngramGateConvFwdOp [#196](https://github.com/Teeeio/advanced_compiler_agent/pull/196)

项目组 · 核对指标、官方用例和计时边界

公共改动单独评审。保留原路径做同卡开关对照，核对所有受影响算子的正确性、逐例耗时与全量均值，出现回退先停用。

## 共享编译器补丁线索

**6 个算子附相同的编译器说明**　[DeltaNetRecurrentFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/DeltaNetRecurrentFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[GQABwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/GQABwdOp/submission/candidate/OPENTILE_COMPILER.md)、[GemmFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/GemmFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[MoEPostPermuteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/MoEPostPermuteFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[PagedKVCacheWriteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/PagedKVCacheWriteFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[TopKMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/TopKMaskFwdOp/submission/candidate/OPENTILE_COMPILER.md)

说明文件相同不代表每个算子都依赖该补丁。先复核生成指令并隔离补丁收益，再评估是否统一纳入工具链。


## 等待审核

[#204](https://github.com/Teeeio/advanced_compiler_agent/pull/204)、[#203](https://github.com/Teeeio/advanced_compiler_agent/pull/203)、[#200](https://github.com/Teeeio/advanced_compiler_agent/pull/200)、[#195](https://github.com/Teeeio/advanced_compiler_agent/pull/195)

## 当前反馈

同一算子同一路线只取最后合入的列表。已复现指提交者记录的现象，未做独立复验。

**其他 · 待验证**　EngramGateConvBwdOp · AscendNPU-IR · [#197](https://github.com/Teeeio/advanced_compiler_agent/pull/197) · `算子级`

- 现象　`S1 快照的 engram_gate_conv_kernel/__init__.py 引用了未收录的基线模块，直接导入失败`
- 已试　`本轮移除该失效导入后 perf_opt 内核可正常加载并完成 4 例`
- 下一步　`后续迁移统一整理包导出`

**其他 · 待验证**　EngramGateConvFwdOp · AscendNPU-IR · [#196](https://github.com/Teeeio/advanced_compiler_agent/pull/196) · `算子级`

- 现象　`S1 快照的 engram_gate_conv_kernel/__init__.py 引用了未收录的基线模块，直接导入失败`
- 已试　`本轮移除该失效导入后 perf_opt 内核可正常加载并完成 4 例`
- 下一步　`后续迁移统一整理包导出`

**其他 · 已复现**　ChainSpeculativeSamplingFwdOp · OpenTileIR · [#157](https://github.com/Teeeio/advanced_compiler_agent/pull/157) · `算子级`

- 现象　`七例平均 MBU 为 27.544%，距 90% 目标还差 62.456 个百分点；双向早停在 OpenTileIR 后端报 ub.poison`
- 已试　`v9 放大大 batch 扫描块后，平均 MBU 由 24.590% 提高到 27.544%，双向早停编译失败后回退`
- 下一步　`最小化复现 ub.poison，并分别验证双向早停与小 batch 的选择并行度`

**其他 · 已复现**　Mamba2FwdOp · OpenTileIR · [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205) · `算子级`

- 现象　`当前OpenTileAS后端scan仅支持单输入单输出，tuple-scan方案阻塞`
- 已试　`已独立核实源码限制，分段summary+carry仅设计无代码未测`
- 下一步　`后端解锁需单独评估授权，不盲改全局编译器`

**分桶统计 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `gpt2-b17-mixed-float16`

- 现象　`混合 k 用例完整耗时 24.622 微秒，MBU 8.675%`
- 已试　`旧版同轮诊断关闭概率搜索后从 24.253 降至 11.346 微秒，短列表方案不适合全部行`
- 下一步　`试验按行的 k 和候选规模分组，先核算分组成本`

**向量转换 · 已复现**　CausalConv1dUpdateFwdOp · OpenTileIR · [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184) · `算子级`

- 现象　`conv_state 3 交错使 1D stride-3 退化为标量 gather，[C,3] reshape 被推回 vload/vstore 报 cannot row-pad，row-pad 到 16 后 b64 写回 30 到 35 微秒`
- 已试　`试过 1D stride-3、[C,3] tile 加 trans 加 extract_slice、masked 周期 vstore（2218 微秒）、stride-3 insert_slice（90 微秒）、trans 加 reshape 后 store 运行时 0x7bc9b`
- 下一步　`需要 OpenTileAS 支持 [C,3] 紧凑 vstore 或修 SIMT stride 非 1`

**向量转换 · 已复现**　GQAPagedFwdOp · OpenTileIR · [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190) · `llama-8b-fp8kv-decode-float16-float8_e4m3fn`

- 现象　`FP8 Q/KV 不能直接进 dot；整池 E4M3→16 位反量化后正常，FP8 decode 1.33ms（1.11–1.15× IR），但多一次全池读写`
- 已试　`1D flat 反量化 36.7ms，2D persistent [16,256] 降到 1.33ms；fused 进主内核未试（UB/转换图限制）`
- 下一步　`上游支持 AIV fp8 向量 cast 写入 L1 或 fp8 dot`

**向量转换 · 已复现**　GQAVarlenFwdOp · OpenTileIR · [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154) · `llama-8b-fp8-float8_e4m3fn-bfloat16`

- 现象　`FP8 载入无法原生 cast 进 dot，需 uint8 位视图加软件 e4m3 解码；官方 verify 的 input-preservation 检查在 aclnnIsClose 上不支持 float8`
- 已试　`沿用 MLAPaged 的 uint8 加软件解码预 pass；driver 里只把 float8 的 unchanged 比较换成位视图，5 例 fp8 verify 通过`
- 下一步　`支持 float8 原生载入与 cast，并让 aclnnIsClose 支持 float8`

**向量转换 · 已复现**　MLAKVCacheWriteFwdOp · OpenTileIR · [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182) · `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32`

- 现象　`fp8-rope 27.1us、MBU 17.07%，主 kernel 向量时间 6.98us，FP8 量化被 outline 成 64-lane SIMD VF`
- 已试　`已试 2D 半块旋转、where 链 clamp、deinterleave/interleave 拆分，仍未达 IR 11.9us`
- 下一步　`需要 OpenTileAS 暴露可用的 SIMT VF 或低开销 E4M3 转换与除法指令`

**向量转换 · 已复现**　MLAPagedFwdOp · OpenTileIR · [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183) · `kimi-k2-fp8-bfloat16-float8_e4m3fn`

- 现象　`fp8→bf16 转换图不能进 dot（padded NZ scatter），原生 fp8 cast 预转换报 static vector expansion exceeds 1024 tiles，kimi 只能整池算术预转换，MFU 12.36%`
- 已试　`手算转换进 64×64 dot 可编译但 UB 只够小块，bitcast 非法，整核实测 3.65ms 预转换`
- 下一步　`支持 AIV 上 fp8 向量 cast 写入 L1 或 fp8 dot`

**向量转换 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194) · `qwen3-235b-fp8-bfloat16-float8_e4m3fn`

- 现象　`FP8 例约 10.8 微秒，MBU 73.2%，仍受向量转换限制`
- 已试　`调整 R=16→8 后 11.77→10.77 微秒`
- 下一步　`若 OpenTileAS 支持饱和位/展开 SIMD VF 可继续提速`

**向量转换 · 已复现**　SelectiveScanFwdOp · OpenTileIR · [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188) · `mamba-2.8b-decode-b64-bfloat16`

- 现象　`首版 [DB,N] 状态朝向的 readout 为 64 次 16-lane vcadd，向量利用率 1/4；decode-b64 97.9µs、MBU 28.7%`
- 已试　`改 [N,DB] 整宽 vadd 加状态 tl.trans 后 51.6µs、MBU 54.4%；decode-bf16 4.23µs 已快于 IR`
- 下一步　`需要后端支持更宽的归约与更低的 tl.trans 成本`

**启动开销 · 已复现**　Conv2dFwdOp · AscendNPU-IR · [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226) · `classifier-1x1-float16`

- 现象　`Event 口径下 19/31 例是 78 到 96µs 的主机提交间隙地板，device-busy 口径 3.7 到 7.2µs；classifier device-busy 3.716µs，80% 预算仅 0.34µs`
- 已试　`24/31 例 80% 预算低于 1.5µs；event 地板 78.4µs、device-busy 地板 3.7µs`
- 下一步　`请确认小形状按地板豁免或以绝对延迟评估`

**启动开销 · 已复现**　EngramGateConvBwdOp · AscendNPU-IR · [#197](https://github.com/Teeeio/advanced_compiler_agent/pull/197) · `train-s32-float16`

- 现象　`小用例 4.9～12.1 微秒，声明字节仅 0.09～3.57 MB，平均 MBU 不足 9%`
- 已试　`沿用旧 perf_opt 快照补测，未再改核`
- 下一步　`需项目方确认小形状结构上限豁免`

**启动开销 · 已复现**　EngramGateConvFwdOp · AscendNPU-IR · [#196](https://github.com/Teeeio/advanced_compiler_agent/pull/196) · `train-s32-float16`

- 现象　`小用例 4.9～12.1 微秒，声明字节仅 0.09～3.57 MB，平均 MBU 不足 9%`
- 已试　`沿用旧 perf_opt 快照补测，未再改核`
- 下一步　`需项目方确认小形状结构上限豁免`

**启动开销 · 已复现**　FFTC2CFwdOp · AscendNPU-IR · [#231](https://github.com/Teeeio/advanced_compiler_agent/pull/231) · `latency-4k-complex64`

- 现象　`单例 20.91 us，MBU 0.20%，小规模用例受发射与 host 派发主导`
- 已试　`已按官方 3/15/1 GiB 口径单卡独占复测，无同卡设备侧基线对照`
- 下一步　`对比设备核数与期望值，再决定 OpenTileIR 迁移范围`

**启动开销 · 已复现**　FusedTopKFwdOp · AscendNPU-IR · [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221) · `ds-v3-grouped-t1-bfloat16`

- 现象　`小例 1.6 KB 到 0.8 MB 落在 2.5 到 5 µs 设备调度地板（本轮 t1 2.76 µs、kimi-t32 3.16 µs、ds-t32 3.02 µs）`
- 已试　`3 µs 地板下 17 例均值 MBU 上限 12.26%，90% 不可达；同卡空核与最小搬运可复核地板`
- 下一步　`维护者按豁免与验收口径评估，勿继续以均值 MBU 90% 为目标`

**启动开销 · 已复现**　MoEPrePermuteFwdOp · AscendNPU-IR · [#232](https://github.com/Teeeio/advanced_compiler_agent/pull/232) · `decode-t32-bfloat16`

- 现象　`单例 2.08 us，MBU 0.75%，小用例接近发射地板`
- 已试　`7/7 例官方校验通过，等权 MBU 22.33%，ds-v3-ep8-t100-float16 达 70.05%`
- 下一步　`核对 host 派发与设备耗时占比，优化小 batch 用例调度`

**启动开销 · 已复现**　RoPEFwdOp · AscendNPU-IR · [#220](https://github.com/Teeeio/advanced_compiler_agent/pull/220) · `gptj-6b-decode-b32-float16`

- 现象　`短序列单项 MBU 为 18.990%，低于目标，七例平均达标`
- 已试　`已采用 L2 读写提示和按形状分配步长，七例全部输出通过`
- 下一步　`后续复验保留同一配置，并对短调用做启动开销对照`

**启动开销 · 已复现**　EngramDecodeFwdOp · OpenTileIR · [#211](https://github.com/Teeeio/advanced_compiler_agent/pull/211) · `serving-b1-float16`

- 现象　`开发口径 MBU 约 1.0%，B1/B4/B8 均受启动开销和投影访存主导，距 90% 目标较远`
- 已试　`已完成多轮融合与参数搜索，部分候选在共享卡上收益不稳定，未纳入 S2`
- 下一步　`先按仓库 3/15/1GiB 协议补测，再评估小 batch 融合路径`

**启动开销 · 已复现**　GQADenseWithLSEFwdOp · OpenTileIR · [#191](https://github.com/Teeeio/advanced_compiler_agent/pull/191) · `llama-8b-short-float16`

- 现象　`短例 47.7/48.5 微秒，MFU 仅 48.2%/47.4%，拉低 6 例平均到 66.29%`
- 已试　`对比训练接口加独立 LSE 核更慢，已改推理接口直接输出 LSE`
- 下一步　`继续压缩短例固定开销与 tile 利用率`

**启动开销 · 已复现**　MHCPreFwdOp · OpenTileIR · [#210](https://github.com/Teeeio/advanced_compiler_agent/pull/210) · `hidden-1280`

- 现象　`开发口径延迟受小 shape 启动开销主导，单 kernel MBU 约 0.6%，距 90% 目标较远`
- 已试　`已对比分块分组与参数搜索，部分方案仅有噪声收益，保留当前实现`
- 下一步　`按仓库 3/15/1GiB 协议复测，并继续评估小 shape 的融合与调度`

**启动开销 · 已复现**　MLAKVCacheWriteFwdOp · OpenTileIR · [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182) · `kimi-k2-rope-bfloat16-bfloat16-bfloat16`

- 现象　`kimi 7.8us、MBU 2.50%（IR 3.5us），decode 2.1us、odd 2.5us，小例受 3 kernel 启动地板限制`
- 已试　`已把 R 扫到 16/4/1 并尽量减少 interleaved 的额外 2 次 launch，decode 已略高于 IR`
- 下一步　`需要项目组按小例发射地板调整 S4 门槛或允许 N 很小时走单 kernel 回退`

**启动开销 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194) · `llama-8b-decode-bfloat16-bfloat16`

- 现象　`小用例约 1.4～2.6 微秒，MBU 不足 26%`
- 已试　`已调 R 分派并验证公共 scatter 库更慢`
- 下一步　`需项目方确认小形状启动地板豁免`

**并行调度 · 已复现**　DeltaNetFwdOp · AscendNPU-IR · [#174](https://github.com/Teeeio/advanced_compiler_agent/pull/174) · `prefill-16k-bfloat16`

- 现象　`分块准备与状态扫描分别耗时 160.707 和 197.853 微秒`
- 已试　`拆分求解后总耗时 371.263 微秒。完整融合去掉三份中间矩阵读写，但每路递推从 256 步增至 512 步，总耗时 1488.232 微秒`
- 下一步　`保留 W 和 U 的并行求解，单独对照扫描内重建注意力矩阵的收益`

**并行调度 · 待验证**　FP8LightningIndexerFwdOp · AscendNPU-IR · [#181](https://github.com/Teeeio/advanced_compiler_agent/pull/181) · `chunk-prefill-bfloat16`

- 现象　`chunk-prefill-bfloat16 的 MFU 为 2.803%，全量平均 110.390%，具体瓶颈仍需核对`
- 已试　`按固定种子复测，保留全部样本`
- 下一步　`分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略。`

**并行调度 · 已复现**　FusedTopKFwdOp · AscendNPU-IR · [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221) · `qwen3-235b-t4096-bfloat16`

- 现象　`同候选四轮 raw mean 2.8146/2.3346/2.4800/2.1495%，离群为单样本 1.6 到 9.9 ms 而 AIV cycles 正常；base1 的 279 µs 即此类离群`
- 已试　`采用离群最少且 raw 最高的 a 轮并保留全部样本；median-based 四轮 3.06/3.03/2.96/3.06%，同窗基线 3.067%，彼此一致`
- 下一步　`共享卡干净窗口复测或按 median 与 cycles 复核`

**并行调度 · 已复现**　GLAChunkFwdOp · AscendNPU-IR · [#233](https://github.com/Teeeio/advanced_compiler_agent/pull/233) · `train-2k-float16`

- 现象　`单例 116.09 us，MFU 0.95%，短序列用例固定开销占比更高`
- 已试　`长序列 train-16k 用例 1.20%，仅小幅提升`
- 下一步　`核对核数 grid 与尾波，评估跨序列批内并行`

**并行调度 · 待验证**　NSACompressedVarlenFwdOp · AscendNPU-IR · [#179](https://github.com/Teeeio/advanced_compiler_agent/pull/179) · `prefill-ragged-bfloat16`

- 现象　`prefill-ragged-bfloat16 的 MBU 为 87.365%，全量平均 99.235%，具体瓶颈仍需核对`
- 已试　`本次按固定种子复测并保留全部样本，未单独拆分流水耗时`
- 下一步　`用等长和变长请求对照各核任务数、尾块占用及归一化耗时，复核空行与跨请求边界。`

**并行调度 · 待验证**　AmaxFwdOp · OpenTileIR · [#224](https://github.com/Teeeio/advanced_compiler_agent/pull/224) · `算子级`

- 现象　`动态分片的实际领取和跨核合并代价未知`
- 已试　`假设每次领取 10 ns，72 种离线模型均未在四组各省 500 ns`
- 下一步　`需验证单次调用内的低开销分配和合并，计入初始化、同步和最终写回`

**并行调度 · 已复现**　DeltaNetChunkFwdOp · OpenTileIR · [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192) · `train-16k-float16`

- 现象　`scan 跨 chunk 状态串行，train 例 B*H=8、VB=32 仅 16 task（28 核用 16）`
- 已试　`VB=16 实测更慢，VB=32 与 64 在 train 持平`
- 下一步　`chunk 并行扫描或 split-DK 归约写法`

**并行调度 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `train-16k-bfloat16`

- 现象　`跨块递推依赖仍在，仅扩展反向递推并行度会增加其他阶段耗时`
- 已试　`将矩阵乘前移后递推从 162 降到 72 微秒，门控却从 55 升到 291 微秒，已回退`
- 下一步　`先减少门控与梯度之间的重复读写，同时核对三段总耗时`

**并行调度 · 已复现**　GQAPagedFwdOp · OpenTileIR · [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190) · `llama-8b-serving-step-float16-float16`

- 现象　`qtile 每 program 一个 query 头，B*H=1024 个 program；单 token 请求按分组 decode 分流后 1.70ms（0.35× IR）`
- 已试　`1024-token 请求只有 32 个重 program（28 核 2 波）；qblock 并行版因 BQ 投影编译失败`
- 下一步　`支持 q-block 级并行（当前 qbi 循环在 program 内）或 split-KV`

**并行调度 · 待验证**　MLADecodeWithKVCacheFwdOp · OpenTileIR · [#177](https://github.com/Teeeio/advanced_compiler_agent/pull/177) · `ds-v3-serving-batch-bfloat16`

- 现象　`当前仍有拼接和转置拷贝，开销占比未量化`
- 已试　`放大矩阵乘分块后两例耗时下降，未单独评估其他环节`
- 下一步　`单请求优先评估沿 KV 序列切分并合并局部 softmax 统计量，批量场景优先消除 K 的拼接和 V 的连续化拷贝。`

**并行调度 · 已复现**　MLAPagedFwdOp · OpenTileIR · [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183) · `ds-v3-ragged-bfloat16-bfloat16`

- 现象　`B=8、H=128 只有 16 个 task（28 核用 16），最长请求 40 页；split-KV+combine 的段循环加 partial 存储被跨核 sync 校验拒绝，MFU 10.44%`
- 已试　`SEG=2/4、stages 1/2、两种 partial 布局与循环起点改法都编译失败`
- 下一步　`修跨核 sync 分析或给合法写法`

**并行调度 · 已复现**　Mamba2FwdOp · OpenTileIR · [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205) · `算子级`

- 现象　`round2内部Q128组合median收益19.68%/28.24%但均值长尾与回退用例仍在`
- 已试　`两独立全8窗口与候选筛选证据保留，未采用新候选`
- 下一步　`稳定复核round2组合，未稳定前保持默认Tri128`

**并行调度 · 已复现**　MoEGroupedGemmFP8FwdOp · OpenTileIR · [#208](https://github.com/Teeeio/advanced_compiler_agent/pull/208) · `qwen3-235b-dec-b256-down`

- 现象　`K 等于 1536 短流水，128 任务 4.57 波尾波，128B 行段 MTE2 约 50GB/s 每核，平均 MBU 74.77%`
- 已试　`已试 BN512、BK256、quad128、K-unroll 与 dual128，均未超过现有实现`
- 下一步　`下一步试真 BK256 与四分之一粒度尾波，或核间显式负载均衡`

**并行调度 · 已复现**　NSATopKVarlenFwdOp · OpenTileIR · [#212](https://github.com/Teeeio/advanced_compiler_agent/pull/212) · `prefill-long-context-bfloat16`

- 现象　`开发口径平均 MBU 约 3.9%，长上下文用例距离 90% 目标差距较大`
- 已试　`已对 importance/topk 参数与配对方案做对照，4-token 批处理触发编译器失败`
- 下一步　`按仓库协议复测，并继续拆分 importance 与 topk 的耗时占比`

**并行调度 · 已复现**　NSAVarlenFwdOp · OpenTileIR · [#214](https://github.com/Teeeio/advanced_compiler_agent/pull/214) · `prefill-2x4k-float16`

- 现象　`开发口径平均 MBU 约 0.93%、MFU 约 0.24%，四例距 50% 目标均有差距`
- 已试　`已尝试 head grouping 与动态 selected 循环，MIX tl.dot 分组方案运行时同步失败`
- 下一步　`按仓库协议复测代表用例，并继续评估并行调度与稀疏块加载`

**并行调度 · 已复现**　SelectiveScanFwdOp · OpenTileIR · [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188) · `mamba-130m-no-gate-float32`

- 现象　`B=1 D=1536 只有 24 个 program（56 核用 43%）；DB=128 只剩 12 个更慢；MBU 2.33% 对 IR 11.78%`
- 已试　`DB 32/64/128/256 已扫；N 维拆核加 fp32 y 部分和二次归约未做（预估 130m 2.3→6%）`
- 下一步　`需要 N 维拆分与跨 program 归约的可用方案`

**归约 · 待验证**　MinPMaskFwdOp · AscendNPU-IR · [#178](https://github.com/Teeeio/advanced_compiler_agent/pull/178) · `llama-8b-b1-bfloat16`

- 现象　`llama-8b-b1-bfloat16 的 MBU 为 10.297%，全量平均 97.395%，具体瓶颈仍需核对`
- 已试　`本次按固定种子复测并保留全部样本，未单独拆分流水耗时`
- 下一步　`固定词表与 dtype，对照不同分片数的最大值归约和同步时间，复核阈值附近与负无穷输出。`

**归约 · 已复现**　AmaxFwdOp · OpenTileIR · [#224](https://github.com/Teeeio/advanced_compiler_agent/pull/224) · `算子级`

- 现象　`R35 对照版两个 4 MiB 短例 MBU 为 63.565% 和 63.583%`
- 已试　`R36 提前归约并合读尾段，完整调用反而多用 111 和 150 ns`
- 下一步　`先验证新读取与合并能否在两例各净省 0.5 µs，再做五例同卡正反序对照`

**整块搬运 · 已复现**　MoEPrePermuteFwdOp · AscendNPU-IR · [#232](https://github.com/Teeeio/advanced_compiler_agent/pull/232) · `prefill-t512-bfloat16`

- 现象　`单例 3.25 us，MBU 7.71%，搬运量小且未吃满带宽`
- 已试　`已排除卡共享抖动，15 次采样均值与中位数比 1.00`
- 下一步　`继续评估小规模用例合并搬运与网格配置`

**整块搬运 · 待验证**　SSDChunkStateFwdOp · AscendNPU-IR · [#180](https://github.com/Teeeio/advanced_compiler_agent/pull/180) · `mamba2-1p3b-float16-float32`

- 现象　`mamba2-1p3b-float16-float32 的 MBU 为 101.889%，全量平均 150.145%，具体瓶颈仍需核对`
- 已试　`本次按固定种子复测并保留全部样本，未单独拆分流水耗时`
- 下一步　`固定头数与数据类型，对照有无 seq_idx 的搬运和掩码耗时，核对 96 头边界和未对齐输入。`

**整块搬运 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `llama-8b-b1-bfloat16`

- 现象　`单行 BF16 完整耗时 6.517 微秒，单例 MBU 90% 对应 0.356 微秒`
- 已试　`去掉全部选择计算，56 路纯读写仍需 2.237 微秒，折算 MBU 14.334%`
- 下一步　`复核小搬运并行布局、地址步长及生成指令`

**整块搬运 · 已复现**　ChainSpeculativeSamplingFwdOp · OpenTileIR · [#157](https://github.com/Teeeio/advanced_compiler_agent/pull/157) · `算子级`

- 现象　`候选复现说明中的 E1 对照显示，写冲刷后流式读 676 GB/s，读冲刷后 1366 GB/s`
- 已试　`E2 显示所试的 OpenTile 缓存提示未降级为 NOTALLOC_KEEP，v9 保留纯 OpenTileIR 路线`
- 下一步　`核对 L2 缓存提示的编译产物，验证 OpenTile 后端是否能支持该提示与双缓冲`

**整块搬运 · 待验证**　GQADenseBwdOp · OpenTileIR · [#218](https://github.com/Teeeio/advanced_compiler_agent/pull/218) · `llama-8b-short-bfloat16`

- 现象　`下三角 dS 仍需跨内核写回再读取，耗时占比未知`
- 已试　`融合计算并交错调度后耗时从 2390.046 降至 253.452 微秒`
- 下一步　`拆分三个内核计时，对照分块重算和全局暂存`

**整块搬运 · 已复现**　GQAVarlenFwdOp · OpenTileIR · [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154) · `qwen-ragged-rope-bfloat16`

- 现象　`interleaved 预旋转的 masked 3-D tile 与移位读被 scalarize，最初 40–50ms，改 grid=T 无 mask 加 clamp 后仍 6.7ms（约 42× IR）`
- 已试　`对照同规模无移位 elementwise kernel 34µs；试过 masked tile、clamp、int16/fp16 bitcast（编译失败）`
- 下一步　`对照地址步长与生成的 DMA 指令，支持 masked 连续 load 的向量化`

**整块搬运 · 已复现**　MLAKVCacheWriteFwdOp · OpenTileIR · [#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182) · `ds-v3-prefill-bfloat16-bfloat16`

- 现象　`prefill 16.5us、MBU 143.09%（IR 15.0us），576 宽 cache 行只能 512+64 两次 1D store，逐行 slot 地址为标量链`
- 已试　`已试 R=8/16/32/64 与拆半/不拆半，R=32 拆半最佳；主 kernel MTE2/MTE3 与标量时间并存`
- 下一步　`需要 576 宽单次 tile 写入或可向量化的 slot 地址生成，才能追上 IR 的 157%`

**正确性 · 已复现**　AmaxFwdOp · OpenTileIR · [#224](https://github.com/Teeeio/advanced_compiler_agent/pull/224) · `算子级`

- 现象　`前四例边界测试索引 2 和 3 的正负零符号有差异，8 到 10 的 NaN 编码有差异`
- 已试　`数值和 NaN 位置检查通过，未认定逐位一致`
- 下一步　`用正式 GPU 同输入参考和原生 TileOPs 比较器核实全部输出`

**正确性 · 已复现**　CausalConv1dUpdateFwdOp · OpenTileIR · [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184) · `算子级`

- 现象　`bf16 tl.sum 对 [C,3] 结果错（err 5.0）；compile_mode=simt 对 stride 非 1 算错、f32 到 bf16 cvt 让 ccec 崩溃`
- 已试　`先转 f32 再 sum，避开 SIMT 与 trans 加 reshape，保持 SIMD`
- 下一步　`修 bf16 reduce、SIMT strided、trans 加 reshape`

**正确性 · 已复现**　DeltaNetChunkFwdOp · OpenTileIR · [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192) · `train-16k-float16`

- 现象　`寄存器 loop-carried state 喂回 dot 被误编译：chunk0 正确、chunk1 起错，o max_abs_err 0.18`
- 已试　`num_stages=1 仍错、multibuffer=False 挂死，state 改走 S 全局内存后正确`
- 下一步　`修 loop-carried state 跨迭代依赖或给合法写法`

**正确性 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `train-16k-bfloat16`

- 现象　`两个未采用的梯度重排候选最大误差分别为 0.01735 和 0.02645，均超出原生容差`
- 已试　`对照实现通过四输出检查，保留原记录中单处门控改用 BF16 后的异常线索`
- 下一步　`固定输入逐个还原矩阵乘次序和精度转换，核对四路梯度并提取最小复现`

**正确性 · 待验证**　GQADenseBwdOp · OpenTileIR · [#218](https://github.com/Teeeio/advanced_compiler_agent/pull/218) · `llama-70b-short-bfloat16`

- 现象　`分组 dK 用 FP16 点积输入，极值范围未验证`
- 已试　`原先一处超差已修复，固定清单 16 例均通过`
- 下一步　`补测大幅值与极小梯度，核查溢出和下溢`

**正确性 · 已复现**　GQAVarlenFwdOp · OpenTileIR · [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154) · `gpt-oss-rope-interleaved-bfloat16`

- 现象　`interleaved RoPE 的 stride-2 全局 load 喂 tl.dot 时，完整 attention kernel 把 Q tile 行 ≥ BM/2 读成 0；同样形状/掩码/循环的孤立 probe 正确`
- 已试　`改用独立的 elementwise 预旋转 kernel（无 dot）后该例与 qwen-ragged-rope 等 4 例 verify 通过`
- 下一步　`修复 OpenTileAS 的 layout 传播，让 stride-2 load 经向量算术后也能正确进 dot`

**正确性 · 待验证**　MoEGroupedGemmFP8FwdOp · OpenTileIR · [#208](https://github.com/Teeeio/advanced_compiler_agent/pull/208) · `算子级`

- 现象　`无效行 count 到 M 区间写回非零值，官方 verify 仅比较 valid rows，沿用家族口径且不越界不跨组，非对齐 shape 走 masked 回退`
- 已试　`已在 M 等于 65 边界与全量 14 例验证安全回退`
- 下一步　`若后续评审要求无效行清零，再补 masked 写回路径`

**正确性 · 待验证**　SelectiveScanFwdOp · OpenTileIR · [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188) · `mamba-130m-no-gate-float32`

- 现象　`max_abs_err 1.013e-5 贴 fp32 1e-5 容差上限（IR 9.95e-6）；全 fp32 计算`
- 已试　`非官方形状更大 initial_states 合成例曾单点 2.1e-5 相对超差；官方 9 例全过`
- 下一步　`需要非官方形状与更大初值的精度余量评估`

**流水同步 · 待验证**　GQADenseWithLSEFwdOp · AscendNPU-IR · [#217](https://github.com/Teeeio/advanced_compiler_agent/pull/217) · `llama-8b-short-float16`

- 现象　`生成代码显示K和Q从显存到片上与QK矩阵乘同拍，V提前2拍；手动提前K和Q一拍后短例约38微秒基本持平`
- 已试　`已试任务延迟提示与手动阶段分离预取，前者约48微秒，后者长例约222微秒更慢`
- 下一步　`核对硬件搬运队列重叠与向量写回瓶颈，定位短例真正关键路径`

**流水同步 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `llama-8b-b1-float32`

- 现象　`两段拷贝间增加一次跨核同步后，耗时从 3.025 增至 3.181 微秒`
- 已试　`固定 16 路布局对照，每组 15 个窗口，差额含流水停顿与抖动`
- 下一步　`评估短列表选择与跨核归并能否减少等待`

**流水同步 · 已复现**　DeltaNetChunkFwdOp · OpenTileIR · [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192) · `算子级`

- 现象　`10-dot Neumann 链静态展开编译失败：cross-core Event requires more physical slots，events=52 edges=1326`
- 已试　`改 runtime 循环每级 2 dot 后通过，prep 仍需 13 dot/chunk`
- 下一步　`放宽跨核 event 槽位或允许静态展开复用`

**流水同步 · 已复现**　GQAPagedFwdOp · OpenTileIR · [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190) · `llama-8b-p16-float16-float16`

- 现象　`p16 每页只有 16 个 key，256 次页循环 + 小 N dot，仅 19.6% MBU（IR 82.1%），0.24×`
- 已试　`窗口剪页已做；多页合并因逐行页表退化成 gather（约 600× 慢）、reshape/split 编译失败、cat 只 1D 而放弃`
- 下一步　`支持 N=64 的跨页 K/V 拼接或修 stride-2/逐行地址 lowering`

**流水同步 · 已复现**　MLAPagedFwdOp · OpenTileIR · [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183) · `算子级`

- 现象　`手写 1-tile-lag（QK(j) 与 PV(j-1) 同体）编译失败，报 cross-core Event requires more physical slots（events=28 edges=302）`
- 已试　`stages/warps/unroll/BM/列块均排除，4k 为 MAC 259us 加 MTE1 217us 串行`
- 下一步　`增加跨核 event 槽位或自动跨迭代重叠`

**流水同步 · 已复现**　Mamba2FwdOp · OpenTileIR · [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205) · `mamba2-1p3b-float16`

- 现象　`round3 prefetch repeat中位仅0.966%，preload中位回退9.72%，两候选仅2代表用例性能`
- 已试　`8例正确性双输出通过，负结果完整保留，不采用`
- 下一步　`停止低收益流水与预加载方向，收益不足3%不继续投入`

**流水同步 · 待验证**　SSDChunkScanFwdOp · OpenTileIR · [#219](https://github.com/Teeeio/advanced_compiler_agent/pull/219) · `mamba2-780m-float16`

- 现象　`顺序读入后仍可见同步指令，等待占比未测`
- 已试　`PREV 按行读取将该例中位耗时从 298.696 降至 121.472 微秒`
- 下一步　`分段测量向量准备、L1 传输与矩阵乘，验证跨块双缓冲`

**片上容量 · 已复现**　CausalConv1dUpdateFwdOp · OpenTileIR · [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184) · `算子级`

- 现象　`row-pad 把 [C,3] UB 变成 16C（5.33 倍）：[C,3] load 加 add 加 store 29.9 微秒，[G,48] 无 pad 5.7 微秒，[C,3] 纯 copy 9.0 微秒`
- 已试　`C 扫描 256、768、896、1344、1792 为 53、41、41、41.5、129 微秒；b1 C=128 为 2.70 微秒`
- 下一步　`需要无 padding 的 3 交错 UB 布局或直接支持 3 宽行`

**片上容量 · 已复现**　GQAVarlenFwdOp · OpenTileIR · [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154) · `gemma4-31b-uniform-bfloat16`

- 现象　`dequant 内核 BM=128,D=128 展开 9 个 fp32/int32 临时量 528KiB，超过 253952B 的 UB；opentileas 报 UB planning failed，npu 侧 0x7bc9b`
- 已试　`dequant 改 BM=32；attention 的 gemma D=512 用 BM=32/BN=64，6 例通过`
- 下一步　`给出 UB 与寄存器可用上限及可用 tile 组合，或 UB 溢出时给明确诊断`

**片上容量 · 已复现**　MoEGroupedGemmFP8FwdOp · OpenTileIR · [#208](https://github.com/Teeeio/advanced_compiler_agent/pull/208) · `ds-v3-e8-up-masked`

- 现象　`e8 两例 aic_mte2 91-97%，A 按 16 或 28 个 n-tile 重读；BN512 与 BK256 提取路径 PlanMemory 报 5.1e5-8.4e5 超 UB 253952，permute 与缓存策略不支持`
- 已试　`已试 BN128、BN512、BK256、BK512、chunk 调度与去转置，均退化或编译失败`
- 下一步　`请编译器团队确认 extract_slice UB 计费与布局支持，以解锁 256B 行段与 A 复用`

**环境 · 已复现**　Conv2dFwdOp · AscendNPU-IR · [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226) · `算子级`

- 现象　`CANN 9.2 weekly 的 asc_mmad 只保留 10 参数，上游 conv_bias_mad 仍用 9 参数 bias-offset 重载，13 个 bias 例编译失败；9dfa451 的 GLAChunkFwdOp 重复注册会让 ascend backend 整体加载失败`
- 已试　`改为 10 参（disable_gemv=true、c_matrix_source=true、c_matrix_init_val=false）后 31/31 通过；重复注册用 shim 绕过`
- 下一步　`请上游同步 header 兼容修复，并修 GLAChunk 重复注册`

**环境 · 已复现**　FP8LightningIndexerFwdOp · AscendNPU-IR · [#181](https://github.com/Teeeio/advanced_compiler_agent/pull/181) · `算子级`

- 现象　`GLAChunkFwdOp 重复注册导致目标算子无可用 NPU 后端`
- 已试　`隔离副本排除重复入口后全量用例通过`
- 下一步　`请维护者统一两个 GLA 注册入口`

**环境 · 已复现**　MinPMaskFwdOp · AscendNPU-IR · [#178](https://github.com/Teeeio/advanced_compiler_agent/pull/178) · `算子级`

- 现象　`GLAChunkFwdOp 重复注册导致目标算子无可用 NPU 后端`
- 已试　`隔离副本排除重复入口后全量用例通过`
- 下一步　`请维护者统一两个 GLA 注册入口`

**环境 · 已复现**　NSACompressedVarlenFwdOp · AscendNPU-IR · [#179](https://github.com/Teeeio/advanced_compiler_agent/pull/179) · `算子级`

- 现象　`GLAChunkFwdOp 重复注册导致目标算子无可用 NPU 后端`
- 已试　`隔离副本排除重复入口后全量用例通过`
- 下一步　`请维护者统一两个 GLA 注册入口`

**环境 · 已复现**　SSDChunkStateFwdOp · AscendNPU-IR · [#180](https://github.com/Teeeio/advanced_compiler_agent/pull/180) · `算子级`

- 现象　`GLAChunkFwdOp 重复注册导致目标算子无可用 NPU 后端`
- 已试　`隔离副本排除重复入口后全量用例通过`
- 下一步　`请维护者统一两个 GLA 注册入口`

**环境 · 已复现**　CausalConv1dUpdateFwdOp · OpenTileIR · [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184) · `算子级`

- 现象　`卡 5、未锁频，development-only-unlocked（非 ascend950-profiler-locked-v1），测量时 load 约 28、卡上无他人进程`
- 已试　`15 样本全保留在 results.jsonl`
- 下一步　`正式成绩需锁频独占窗口复测`

**环境 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `算子级`

- 现象　`同进程多个实现共用内核名称时出现运行时错误 507015，首次批次未计分`
- 已试　`更换进程并分配独立符号后启动成功，尚未确认根因`
- 下一步　`用独立最小样例核对混合核与向量核同名时的派发元数据`

**环境 · 已复现**　MLADecodeWithKVCacheFwdOp · OpenTileIR · [#177](https://github.com/Teeeio/advanced_compiler_agent/pull/177) · `算子级`

- 现象　`当前 Python 3.11.15 和 torch 2.10 与 S3 指定版本不一致`
- 已试　`同卡对照两例均提速，数据仅用于开发定位`
- 下一步　`使用 Python 3.12.9 和指定 torch 及 TileLang 版本重测`

**环境 · 已复现**　Mamba2FwdOp · OpenTileIR · [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205) · `算子级`

- 现象　`共享未锁频窗口存在长尾波动，round2与round3的均值和中位结论不稳定`
- 已试　`已分窗口保留全部15对AB样本及慢样本，未平均ratios`
- 下一步　`申请稳定登记窗口复核并保持独占锁频条件`

**计算受限 · 待验证**　Conv2dFwdOp · AscendNPU-IR · [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226) · `highres-float16`

- 现象　`3x3、112x112、256 到 512，device-busy 98.6µs（MFU 78.36%），event 145.6µs（MFU 53.06%）；80% 预算 96.6µs`
- 已试　`走 native img2col 3x3 路径，未拆出权重重排、尾块与 cube 利用率各自占比`
- 下一步　`建议用 AIC/AIV profile 对照 roofline，确认剩余约 2µs 是否为可达优化`

**计算受限 · 已复现**　FFTC2CFwdOp · AscendNPU-IR · [#231](https://github.com/Teeeio/advanced_compiler_agent/pull/231) · `scientific-1m-complex128`

- 现象　`单例 17.13 ms，MBU 0.49%，complex128 走回退路径`
- 已试　`10/10 例官方校验通过，等权 MBU 7.63%，距 90% 目标差 82.37 个百分点`
- 下一步　`转 OpenTileIR 重写 C2C 内核，优先 complex128 大长度用例`

**计算受限 · 已复现**　FusedTopKFwdOp · AscendNPU-IR · [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221) · `kimi-k2-t4096-bfloat16`

- 现象　`top-k 选择段 8 轮 argmax，每 token 约 396 AIV cycles；实测 20.9 µs 对 roofline 2.13 µs，ds-t4096 22.6 µs/1.48 µs，qwen-t4096 14.6 µs/0.82 µs`
- 已试　`本轮 T.serial→T.unroll 省约 4% cycles；原始 logits 选择无收益；位掩码清已选变慢；本地 top-8 排序网络未做`
- 下一步　`若继续：每 lane 本地 top-8 排序网络加 lane-head 合并，或每 token 两 warp（避免动态下标），用 AIV cycles 判定`

**计算受限 · 已复现**　GLAChunkFwdOp · AscendNPU-IR · [#233](https://github.com/Teeeio/advanced_compiler_agent/pull/233) · `train-8k-bfloat16`

- 现象　`单例 364.06 us，MFU 1.21%，8 例均在 0.95 至 1.21 个百分点，远低于 80% 目标`
- 已试　`8/8 例官方校验通过并实测，等权 MFU 1.11%，距目标差 78.89 个百分点`
- 下一步　`融合 preprocessing 与 summary 阶段或转 OpenTileIR 重写`

**计算受限 · 已复现**　GQADenseWithLSEFwdOp · AscendNPU-IR · [#217](https://github.com/Teeeio/advanced_compiler_agent/pull/217) · `算子级`

- 现象　`官方6例平均MFU 78.18%，低于80%目标1.82点；短例MFU 59.49%至60.45%，长例86.53%至87.67%`
- 已试　`已试输出写回与缓存提示、合并向量任务、2头共享KV、手动预取等，短例仍约38微秒，长例约210微秒`
- 下一步　`继续评估短例固定开销、核间尾波与向量写回重叠，保持6例官方输入复测`

**计算受限 · 已复现**　DeltaNetChunkFwdOp · OpenTileIR · [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192) · `算子级`

- 现象　`9 例等权均值 MBU 12.122%，距 90% 目标远`
- 已试　`prep 13 dot/chunk、scan 5 dot/chunk，事件计时 prep/scan 约 53/47`
- 下一步　`并行扫描、三角逆分块、省 S 往返，先修编译器`

**计算受限 · 已复现**　GQADenseWithLSEFwdOp · OpenTileIR · [#191](https://github.com/Teeeio/advanced_compiler_agent/pull/191) · `llama-8b-long-float16`

- 现象　`长例约 242 微秒，MFU 75.8%，距 80% 仍差约 4 点`
- 已试　`两种公开注意力接口耗时均约 242 微秒`
- 下一步　`评估 OpenTileIR 分块或新工具链继续优化`

**计算受限 · 已复现**　GQAPagedFwdOp · OpenTileIR · [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190) · `qwen-ragged-rope-float16-float16`

- 现象　`PS=48 + interleaved partial rope + window 的 ragged 例 8.95ms（0.1% MBU，IR 11.4%）；interleaved 的 cos/sin 按列 gather 疑似标量化`
- 已试　`stride-2 列加载 miscompile 后改连续+平移+where；PS=48 强制 BQ=64；cos/sin 全宽表未做`
- 下一步　`向量 gather/查表的合法高效写法，或 48 页无需 pad 的 dot`

**计算受限 · 已复现**　MLAPagedFwdOp · OpenTileIR · [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183) · `算子级`

- 现象　`4 个 16 位大例 32.2–33.7% MFU，IR 前提交 41–43%，MAC 时间相同而 MTE1 217 对 169us`
- 已试　`列块 128/256/512 中 256 最优，BM=32 与 warps=8 更慢`
- 下一步　`L0A/L0B 双缓冲或 L0B 区域别名`

**计算受限 · 已复现**　MLAVarlenBwdOp · OpenTileIR · [#215](https://github.com/Teeeio/advanced_compiler_agent/pull/215) · `ds-v3-8x4k-bfloat16`

- 现象　`开发口径平均 MBU 约 2.7%，反向计算量大且长序列耗时高，距 90% 目标较远`
- 已试　`已完成 causal skip 与 D buffer 结构优化，进一步参数搜索无稳定增益`
- 下一步　`按仓库协议补测，并核对 dq 与 dkdv 两条 kernel 的占比`

**计算受限 · 已复现**　MLAVarlenFwdOp · OpenTileIR · [#213](https://github.com/Teeeio/advanced_compiler_agent/pull/213) · `ds-v3-8x4k-float16`

- 现象　`开发口径平均 MBU 约 5.1%，长序列用例耗时高，距 90% 目标较远`
- 已试　`已评估 full-tile 拆分与 BM/BN 参数，部分配置无稳定收益`
- 下一步　`按仓库协议补测，并继续评估长序列分块与流水配置`

**计算受限 · 已复现**　SelectiveScanFwdOp · OpenTileIR · [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188) · `bare-scan-bfloat16`

- 现象　`每 token 7 个 outlined VF、29 个 set/wait flag，VF 间 UB 往返；aiv_vec 0.995、mte2 0.623；MBU 5.97% 对 IR 9.84%`
- 已试　`loop_unroll 2/4、手写 2-token 预取、token 分块 extract 均更慢（后者栈溢出）；num_warps 无差别`
- 下一步　`需要 OpenTileAS 提供更低开销的 VF 融合或显式寄存器级写法`

**验收口径 · 待验证**　Conv2dFwdOp · AscendNPU-IR · [#226](https://github.com/Teeeio/advanced_compiler_agent/pull/226) · `算子级`

- 现象　`最新规则把 Conv2dFwdOp 钉在 case_set=conv2d-delivery-event；其 Event 计时含约 80µs 主机提交间隙，31 例最小延迟 78.4µs，80µs 地板下均值上限约 6.8%，本包 4.7625%`
- 已试　`同候选标准 FFTS device-busy 干净轮均值 14.84%，可复现；两口径约差 3.1 倍`
- 下一步　`请维护者确认该 case_set 是否应改用 device-busy，或说明与旧交付对齐的目的`

**验收口径 · 待验证**　DeltaNetFwdOp · AscendNPU-IR · [#174](https://github.com/Teeeio/advanced_compiler_agent/pull/174) · `算子级`

- 现象　`FLA 参考的 64 阶合并路径曾报 UB 未对齐，正式参考配置待确认`
- 已试　`隔离环境仅给预填充指定 16 行分块，12 例主输出与末状态通过开发校验，另有 CPU 递推交叉检查`
- 下一步　`请维护者确认参考配置及精度阈值，再按团队口径独立复验`

**验收口径 · 已复现**　EngramGateConvBwdOp · AscendNPU-IR · [#197](https://github.com/Teeeio/advanced_compiler_agent/pull/197) · `算子级`

- 现象　`4 例平均 MFU 不足 0.2%，无法以 MFU 80% 作为目标；MBU 90% 也远超物理上限`
- 已试　`双指标复算确认`
- 下一步　`建议允许按结构上限报阻塞或调整目标`

**验收口径 · 已复现**　EngramGateConvFwdOp · AscendNPU-IR · [#196](https://github.com/Teeeio/advanced_compiler_agent/pull/196) · `算子级`

- 现象　`4 例平均 MFU 不足 0.2%，无法以 MFU 80% 作为目标；MBU 90% 也远超物理上限`
- 已试　`双指标复算确认`
- 下一步　`建议允许按结构上限报阻塞或调整目标`

**验收口径 · 待验证**　FFTC2CFwdOp · AscendNPU-IR · [#231](https://github.com/Teeeio/advanced_compiler_agent/pull/231) · `算子级`

- 现象　`旧交付 events 口径 MBU 6.41% 与新口径不可直接对比`
- 已试　`本轮官方环境 10 例实测等权 7.63%，全部校验通过`
- 下一步　`以本轮新口径为准，迁移后同条件对照`

**验收口径 · 待验证**　FusedTopKFwdOp · AscendNPU-IR · [#221](https://github.com/Teeeio/advanced_compiler_agent/pull/221) · `算子级`

- 现象　`新旧 MBU 不同口径：device-busy 2.2443% 对历史 events/cont 1.27/1.56%，差 5 到 9 µs 主机地板；旧 MANIFEST roofline 3.8% 亦按旧口径`
- 已试　`本包按当前官方 3/15/1 GiB 协议复测 17 例；建议维护者确认豁免材料是否需按新口径重算 roofline`
- 下一步　`明确豁免所需证据（新口径 roofline 12.3%）`

**验收口径 · 待验证**　GLAChunkFwdOp · AscendNPU-IR · [#233](https://github.com/Teeeio/advanced_compiler_agent/pull/233) · `算子级`

- 现象　`旧交付 events 口径 MFU 1.314% 与新官方口径不可直接比较`
- 已试　`本轮官方环境 8 例实测等权 1.11%，全部校验通过`
- 下一步　`以本轮新口径为准，迁移后同条件对照`

**验收口径 · 待验证**　MoEPrePermuteFwdOp · AscendNPU-IR · [#232](https://github.com/Teeeio/advanced_compiler_agent/pull/232) · `算子级`

- 现象　`旧交付口径 MBU 6.42% 与新官方口径不可直接比较`
- 已试　`官方 3/15/1 GiB 口径 7 例实测通过，等权均值 22.33%`
- 下一步　`以官方口径结果为准，后续提交同口径对比`

**验收口径 · 待验证**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `算子级`

- 现象　`8 例纯读写等权平均 71.24%，5 个大批量用例均超过 90%`
- 已试　`核对字节哈希与设备计时，只能说明当前布局的表现`
- 下一步　`请联合复测纯读写，确认小批量能否按时延或相对加速比评价，确认前沿用 MBU 90%`

**验收口径 · 待验证**　AmaxFwdOp · OpenTileIR · [#224](https://github.com/Teeeio/advanced_compiler_agent/pull/224) · `算子级`

- 现象　`前两例返回非连续视图，未计额外转连续的开销`
- 已试　`已对照连续写回与额外连续化，保留两版实现`
- 下一步　`请确认输出布局和连续化计时边界，再按确认后的口径复验`

**验收口径 · 已复现**　CausalConv1dUpdateFwdOp · OpenTileIR · [#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184) · `算子级`

- 现象　`路线切换导致均值 61.286% 变为 6.453%（差 54.833 个百分点）；OpenTileIR 内部较旧试点 0.333% 提升 19.4 倍`
- 已试　`4/4 Verify 通过；旧 IR 包完整备份`
- 下一步　`需确认是否保留 OpenTileIR 记录或回退`

**验收口径 · 待验证**　DSAPagedFwdOp · OpenTileIR · [#167](https://github.com/Teeeio/advanced_compiler_agent/pull/167) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 3 例并补齐 results.jsonl`

**验收口径 · 待验证**　DeltaNetChunkBwdOp · OpenTileIR · [#166](https://github.com/Teeeio/advanced_compiler_agent/pull/166) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 9 例并补齐 results.jsonl`

**验收口径 · 已复现**　DeltaNetChunkFwdOp · OpenTileIR · [#192](https://github.com/Teeeio/advanced_compiler_agent/pull/192) · `算子级`

- 现象　`官方 chunkwise_verification 是 Partial(1) 只判 o，官方 runner 要求全输出覆盖会直接失败`
- 已试　`本包 9/9 复合口径：o 走官方 verify，其余 5 输出对仓内 fp32 参考，逐输出字段在 results`
- 下一步　`官方 oracle 补 6 输出，工作负载已有 helper`

**验收口径 · 已复现**　GDNFwdOp · OpenTileIR · [#216](https://github.com/Teeeio/advanced_compiler_agent/pull/216) · `算子级`

- 现象　`官方参考在 NPU 上使用 FP64 受限，当前仅 26/278 例通过官方全输出校验`
- 已试　`另 8 个代表 prefill/varlen 用例通过 CPU 替代参考，未计为官方 Verify 通过`
- 下一步　`需要 CPU 或替代参考的批量验证方案，并安排剩余 244 例的测量预算`

**验收口径 · 待验证**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `算子级`

- 现象　`本轮开发输入由同版 Torch 前向生成，缺少正式 GPU 同输入和独占锁频证据`
- 已试　`已通过原生用例审计及四输出开发校验`
- 下一步　`取得 GPU 输入和独占条件后执行全量 pytest 与三轮逐例复验`

**验收口径 · 待验证**　GLARecurrentFwdOp · OpenTileIR · [#168](https://github.com/Teeeio/advanced_compiler_agent/pull/168) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 8 例并补齐 results.jsonl`

**验收口径 · 已复现**　GQAPagedFwdOp · OpenTileIR · [#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190) · `算子级`

- 现象　`36/36 verify 通过，36 例等权均值 MBU 27.19%（IR 41.9502%，0.65×），0/36 达标；本快照 IR registry 因无关的 GLAChunkFwdOp 重复注册加载失败，无同进程 A/B`
- 已试　`三轮整轮 27.08/27.19/26.94 复现；FP8 参考走本地 uint8 桩；卡 5/4/6 有他人占用`
- 下一步　`按 S3 交接；共享 registry 修复与锁频窗口复测由 lead 推`

**验收口径 · 已复现**　GQAVarlenFwdOp · OpenTileIR · [#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154) · `算子级`

- 现象　`39/39 verify 但等权均值 MBU 9.386%（IR 12.7744%，0.73×），4 个 interleaved rope 例 0.33–0.35% 拉低均值`
- 已试　`采用单一整轮 v13 未拼接；分桶 uniform 1.05×、window 1.26×、gemma 0.71×、fp8 1.40×、rope neox 2.36× 记录在 README 与 experience`
- 下一步　`80% 目标需结构优化；请确认 interleaved/fp8 预 pass 的替换优先级`

**验收口径 · 待验证**　MHADecodePagedWithKVCacheFwdOp · OpenTileIR · [#169](https://github.com/Teeeio/advanced_compiler_agent/pull/169) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 7 例并补齐 results.jsonl`

**验收口径 · 待验证**　MHCPostFwdOp · OpenTileIR · [#170](https://github.com/Teeeio/advanced_compiler_agent/pull/170) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 3 例并补齐 results.jsonl`

**验收口径 · 已复现**　MLAPagedFwdOp · OpenTileIR · [#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183) · `算子级`

- 现象　`6/6 官方 verify 通过，6 例等权均值 MFU 25.77%（IR 前提交 39.0751%，0.66×），0/6 达标`
- 已试　`三轮 25.78/25.41/25.77 复现，FP8 参考走本地两条 uint8 桩`
- 下一步　`按 S3 交接，共享 FP8 参考修复由 lead 推`

**验收口径 · 已复现**　Mamba2FwdOp · OpenTileIR · [#205](https://github.com/Teeeio/advanced_compiler_agent/pull/205) · `算子级`

- 现象　`S3开发证据8/8双输出正确但等权MBU17.3741%距90%尚远，正式验收未完成`
- 已试　`已保留canonical原始样本与环境，未用研究候选替换`
- 下一步　`按统一口径补全量pytest、GPU同输入参考三轮compare_three全输出与分布检查、独占锁频及中位数协议`

**验收口径 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#194](https://github.com/Teeeio/advanced_compiler_agent/pull/194) · `算子级`

- 现象　`7 例中 5 例 flops 为 0，平均 MFU 仅 0.045%，无法以 MFU 80% 作为目标`
- 已试　`逐例复算确认`
- 下一步　`建议按 MBU 目标并说明平均 MBU 结构上限`

**验收口径 · 待验证**　SSDChunkScanFwdOp · OpenTileIR · [#219](https://github.com/Teeeio/advanced_compiler_agent/pull/219) · `算子级`

- 现象　`若计时内完整写回 FP32 输出，单写输出要达到目标就需 2.36544 TB/s`
- 已试　`四例按当前 MFU 80% 判定未达标，缺少实际写回量`
- 下一步　`核实缓存与写回时点，请维护者确认分类，暂沿用 MFU`

**验收口径 · 待验证**　SSDStatePassingFwdOp · OpenTileIR · [#171](https://github.com/Teeeio/advanced_compiler_agent/pull/171) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 6 例并补齐 results.jsonl`

**验收口径 · 已复现**　SelectiveScanFwdOp · OpenTileIR · [#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188) · `算子级`

- 现象　`采用单一整轮 b 均值 MBU 11.612%（IR 18.895%，0.614×）；c 轮 3 例被容器外进程污染；unlocked、卡 6、load 130–164`
- 已试　`首版轮 a 6.6635% 与 c 轮均保留未采用，未删样本；b 轮 9 例无 1.5 倍以上中位离群`
- 下一步　`需要干净/锁频窗口复测，并确认路线切换后的基线`

**验收口径 · 待验证**　TopPMaskFwdOp · OpenTileIR · [#172](https://github.com/Teeeio/advanced_compiler_agent/pull/172) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 9 例并补齐 results.jsonl`

## 历史线索

人工按公开 PR 和随附材料整理，仅供复核。相同算子和路线有新反馈时自动替换。

**其他 · 已复现**　GLARecurrentFwdOp · AscendNPU-IR · [#49](https://github.com/Teeeio/advanced_compiler_agent/pull/49) · `算子级`

- 现象　`异步改写原定只用于单个用例，实际8例共16次编译均被改写。`
- 已试　`在全新编译缓存下核对了改写日志，8例正确性均通过。`
- 下一步　`将编译回调限制在目标内核，并核查同进程其他算子是否受影响。`

**分桶统计 · 已复现**　TopKMaskFwdOp · OpenTileIR · [#137](https://github.com/Teeeio/advanced_compiler_agent/pull/137) · `gpt2-b17-mixed-float16`

- 现象　`混合大K值的行仍回退到全范围二分，该例MBU为1.72%。`
- 已试　`直接比较阈值并去掉键工作区，9例平均MBU从10.56%升至12.00%。`
- 下一步　`评估分桶计数原语能否减少整行扫描，核对掩码逐位一致性。`

**启动开销 · 已复现**　MHCPostFwdOp · AscendNPU-IR · [#99](https://github.com/Teeeio/advanced_compiler_agent/pull/99) · `算子级`

- 现象　`3例耗时集中在1.48至1.78微秒，平均MBU仅3.55%。`
- 已试　`已用单个内核完成混合计算，3例最大绝对误差均为0。`
- 下一步　`锁频复测3例，另评估能否与上下游融合以减少启动次数。`

**启动开销 · 已复现**　MoEPostPermuteFwdOp · OpenTileIR · [#135](https://github.com/Teeeio/advanced_compiler_agent/pull/135) · `算子级`

- 现象　`9例中5例声明读写量仅25至37千字节，耗时约2微秒。`
- 已试　`按隐藏维分块并展开加权累加，9例正确，平均MBU为18.19%。`
- 下一步　`分开测小用例固定开销和大用例带宽，再评估整体提升空间。`

**归约 · 已复现**　FP8QuantPerTokenGroupFwdOp · OpenTileIR · [#144](https://github.com/Teeeio/advanced_compiler_agent/pull/144) · `算子级`

- 现象　`5例完整量化平均MBU为28.78%，减半分块后首例变慢7.15%。`
- 已试　`移除求峰值和动态归一化，极简核逐例选优折算仅32.54%，不计分。`
- 下一步　`先用3072行的两种精度对照新读写路径，再恢复完整归约。`

**片上容量 · 已复现**　GQAVarlenFwdOp · AscendNPU-IR · [#58](https://github.com/Teeeio/advanced_compiler_agent/pull/58) · `算子级`

- 现象　`39例中6个头维度为512的用例失败，Q分块需128 KB，L0A容量仅64 KB。`
- 已试　`其余33例测得平均MBU为14.19%，未计入失败用例。`
- 下一步　`分别拆分两次矩阵乘，按128维分块累加后重测6个失败用例。`

**计算受限 · 待验证**　GQABwdOp · OpenTileIR · [#140](https://github.com/Teeeio/advanced_compiler_agent/pull/140) · `llama-8b-long-bfloat16`

- 现象　`长序列该例MFU为63.86%，MBU仅14.80%，算子按平均MBU计分。`
- 已试　`16例调用设备库的平均MBU为24.85%，纯OpenTileIR约11.25%。`
- 下一步　`分开评估长短序列的计算量和读写量，核对指标是否适用。`

**计算受限 · 待验证**　GemmFwdOp · OpenTileIR · [#90](https://github.com/Teeeio/advanced_compiler_agent/pull/90) · `ds-v3-prefill-o-proj-bfloat16`

- 现象　`该预填用例MFU为99.64%，MBU为10.48%，两项指标差异较大。`
- 已试　`20例混合库路径平均MBU为56.99%，纯OpenTileIR约45%。`
- 下一步　`分别核对预填与解码的计算和访存需求，确认统一指标的适用性。`

**验收口径 · 待验证**　DSAPagedFwdOp · AscendNPU-IR · [#96](https://github.com/Teeeio/advanced_compiler_agent/pull/96) · `算子级`

- 现象　`提交说明使用MFU目标50%，仓库登记的是MBU目标90%。`
- 已试　`3例均通过，平均MFU为23.62%，平均MBU为18.11%。`
- 下一步　`请维护者确认主指标和门槛，再用一致口径安排复测。`

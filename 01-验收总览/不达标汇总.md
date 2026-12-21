# 未达标与豁免清单

[全部算子](验收总表.md) · [性能依据](../02-验收口径/MFU口径.md)

按清单申报分组，保留原始原因。申报豁免需另查同输入、同形状和同类型的 GPU 持平证据。本页不判定审批结果。由 `04-一键验收/generate_report.py` 生成。

<!-- NONCOMPLIANT_START -->
## 未达标 · 36 项

### [AmaxFwdOp](../03-算子交付/AmaxFwdOp/) · wangyikang

MBU 逐 case 算术平均 66.35% < 90%（5 例中 1 例达标）；大形状贴带宽下限，小输出形状走 torch.amax 受启动开销限制；无 GPU 持平证据。

[报告](../03-算子交付/AmaxFwdOp/验收报告.md) · [性能记录](../03-算子交付/AmaxFwdOp/perf/)

### [CausalConv1dFwdOp](../03-算子交付/CausalConv1dFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 60.84% < 90%；瓶颈是向量依赖链/32 寄存器，不是 HBM 总带宽

[报告](../03-算子交付/CausalConv1dFwdOp/验收报告.md) · [性能记录](../03-算子交付/CausalConv1dFwdOp/perf/)

### [ChainSpeculativeSamplingFwdOp](../03-算子交付/ChainSpeculativeSamplingFwdOp/) · lvpanhao

③ 算法/契约：逐位一致（26/26 bit-exact）冻结 element→lane；locate 是严格 fold-left 前缀，两路/树形会破坏逐位；fold 已从 690→196 cycles/步。 见验收报告 §3。

[报告](../03-算子交付/ChainSpeculativeSamplingFwdOp/验收报告.md) · [性能记录](../03-算子交付/ChainSpeculativeSamplingFwdOp/perf/)

### [Conv2dFwdOp](../03-算子交付/Conv2dFwdOp/) · liqianrui

Device profiling ret=35: formal device time unavailable; Event MFU is reference-only and below 80%; H200 reference covers 27/31 cases with a different timing scope

[报告](../03-算子交付/Conv2dFwdOp/验收报告.md) · [性能记录](../03-算子交付/Conv2dFwdOp/perf/)

### [DeltaNetChunkBwdOp](../03-算子交付/DeltaNetChunkBwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 约 24.9% < 90%；递推段逐块串行同步链与三段硬边界，带宽未饱和

[报告](../03-算子交付/DeltaNetChunkBwdOp/验收报告.md) · [性能记录](../03-算子交付/DeltaNetChunkBwdOp/perf/)

### [DeltaNetChunkFwdOp](../03-算子交付/DeltaNetChunkFwdOp/) · fanfangfei

34816 个 64³ 积 × 1.24 µs 的握手税（纯算术地板只需 39 ns/积，握手税 21.6×）+ walk 256 步 × 8 段串行。

[报告](../03-算子交付/DeltaNetChunkFwdOp/验收报告.md) · [性能记录](../03-算子交付/DeltaNetChunkFwdOp/perf/)

### [DeltaNetRecurrentFwdOp](../03-算子交付/DeltaNetRecurrentFwdOp/) · wangyikang

MBU 逐 case 算术平均 56.66% < 90%（8 例中 3 例达标）；小批量与中等网格受固定启动开销及 56 核调度限制，b8-h32/h48/h64 已达标；无 GPU 持平证据。

[报告](../03-算子交付/DeltaNetRecurrentFwdOp/验收报告.md) · [性能记录](../03-算子交付/DeltaNetRecurrentFwdOp/perf/)

### [DSAPagedFwdOp](../03-算子交付/DSAPagedFwdOp/) · guoyihua

计算受限型；v3 净冷 MFU 23.5427% < 90%；向量段与矩阵段串行、缓冲无法双缓冲、工具链不支持重叠

[报告](../03-算子交付/DSAPagedFwdOp/验收报告.md) · [性能记录](../03-算子交付/DSAPagedFwdOp/perf/)

### [FP8LightningIndexerFwdOp](../03-算子交付/FP8LightningIndexerFwdOp/) · liqianrui

C18 聚合 MFU 59.44%，未全部达到 other 类 90%；GPU 精度按用户要求未运行，平台默认频率采样不作正式锁频验收。

[报告](../03-算子交付/FP8LightningIndexerFwdOp/验收报告.md) · [性能记录](../03-算子交付/FP8LightningIndexerFwdOp/perf/)

### [FusedMoEExpertsFwdOp](../03-算子交付/FusedMoEExpertsFwdOp/) · wangyikang

MFU 逐 case 算术平均 27.59% < 90%（11 例中 0 例达标）；decode 受权重带宽限制，预填受组 GEMM 权重搬运与激活尾处理限制；无 GPU 持平证据。

[报告](../03-算子交付/FusedMoEExpertsFwdOp/验收报告.md) · [性能记录](../03-算子交付/FusedMoEExpertsFwdOp/perf/)

### [FusedMoEFwdOp](../03-算子交付/FusedMoEFwdOp/) · wangyikang

MFU 逐 case 算术平均 21.11% < 90%（12 例中 0 例达标）；decode 受权重带宽限制，预填受权重搬运、路由前后处理与激活尾处理限制；无 GPU 持平证据。

[报告](../03-算子交付/FusedMoEFwdOp/验收报告.md) · [性能记录](../03-算子交付/FusedMoEFwdOp/perf/)

### [GemmFwdOp](../03-算子交付/GemmFwdOp/) · wangyikang

MFU 逐 case 算术平均 47.84% < 90%（20 例中 6 例达标）；大预填形状已达标；decode/小 M 形状受权重带宽与启动开销限制；无 GPU 持平证据。

[报告](../03-算子交付/GemmFwdOp/验收报告.md) · [性能记录](../03-算子交付/GemmFwdOp/perf/)

### [GLAChunkBwdOp](../03-算子交付/GLAChunkBwdOp/) · wangyikang

MBU 逐 case 算术平均 7.44% < 90%（8 例中 0 例达标）；256 步串行 chunk 扫描与 BMM/尾处理结构限制，声明字节有效带宽低；无 GPU 持平证据。

[报告](../03-算子交付/GLAChunkBwdOp/验收报告.md) · [性能记录](../03-算子交付/GLAChunkBwdOp/perf/)

### [GQABwdOp](../03-算子交付/GQABwdOp/) · wangyikang

MFU 逐 case 算术平均 3.93% < 90%（16 例中 0 例达标）；短例库路径与长例 in-tree 反向结构的向量/布局/逐元素开销主导；无 GPU 持平证据。

[报告](../03-算子交付/GQABwdOp/验收报告.md) · [性能记录](../03-算子交付/GQABwdOp/perf/)

### [GQADenseBwdOp](../03-算子交付/GQADenseBwdOp/) · liqianrui

MFU 62.22% 未达 90%；H200 公开结果仅覆盖 8 个 BF16 用例，未满足全部用例持平；本轮为未锁频诊断采样。

[报告](../03-算子交付/GQADenseBwdOp/验收报告.md) · [性能记录](../03-算子交付/GQADenseBwdOp/perf/)

### [GQAPagedFwdOp](../03-算子交付/GQAPagedFwdOp/) · fanfangfei

MFU 49.45% 距 80% 仍差 1.62 倍：aiv/aic=2.28 说明向量侧已成主墙，而 M=256 需 128 KiB L0A（L0A 仅 64 KiB，实测设备 trap）、L0C 累加器跨 stage 被编译器禁止、KT=64 的收益只落在 AIC 侧。

[报告](../03-算子交付/GQAPagedFwdOp/验收报告.md) · [性能记录](../03-算子交付/GQAPagedFwdOp/perf/)

### [GQAVarlenFwdOp](../03-算子交付/GQAVarlenFwdOp/) · fanfangfei

cube（1.0836 ms）与向量体（1.2256 ms）已完全重叠到 1.4337 ms，向量体已贴 0.6 拍/条的硬件发射率，只剩每 tile ~330 周期的 fixpipe 串行段，要动它需要更粗的跨单元同步粒度。

[报告](../03-算子交付/GQAVarlenFwdOp/验收报告.md) · [性能记录](../03-算子交付/GQAVarlenFwdOp/perf/)

### [HadamardTransformFwdOp](../03-算子交付/HadamardTransformFwdOp/) · wangyikang

MBU 逐 case 算术平均 76.44% < 90%（7 例中 1 例达标）；预填大形状接近带宽上限，decode 小形状受启动/发射固定开销限制；无 GPU 持平证据。

[报告](../03-算子交付/HadamardTransformFwdOp/验收报告.md) · [性能记录](../03-算子交付/HadamardTransformFwdOp/perf/)

### [KDAFwdOp](../03-算子交付/KDAFwdOp/) · liqianrui

MFU 未达 other 90% 标准；正确性和精度本次按用户范围未重测

[报告](../03-算子交付/KDAFwdOp/验收报告.md) · [性能记录](../03-算子交付/KDAFwdOp/perf/)

### [Mamba2FwdOp](../03-算子交付/Mamba2FwdOp/) · fanfangfei

CB/Cp 的 63× 读放大（327 MB 读 / 5.2 MB 唯一，占 59% 的 DMA），三条复用路径全封（Z3 预算 130.5 > 118 KB、G=2 实测 +27 µs、降 bm 的交换比 1:1.8）。

[报告](../03-算子交付/Mamba2FwdOp/验收报告.md) · [性能记录](../03-算子交付/Mamba2FwdOp/perf/)

### [MHADecodePagedWithKVCacheFwdOp](../03-算子交付/MHADecodePagedWithKVCacheFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 79.33% < 90%；b16 96.44% 贴墙，小用例受启动/波次地板限制

[报告](../03-算子交付/MHADecodePagedWithKVCacheFwdOp/验收报告.md) · [性能记录](../03-算子交付/MHADecodePagedWithKVCacheFwdOp/perf/)

### [MHCPostFwdOp](../03-算子交付/MHCPostFwdOp/) · guoyihua

极小访存/时延型；v3 净冷 MBU 4.04% < 90%；launch floor 主导，实际搬运量极小

[报告](../03-算子交付/MHCPostFwdOp/验收报告.md) · [性能记录](../03-算子交付/MHCPostFwdOp/perf/)

### [MinPMaskFwdOp](../03-算子交付/MinPMaskFwdOp/) · liqianrui

MFU 未达到 90%；H200 公开参考仅 3/7 项 NPU 不慢于 GPU，未满足整体性能豁免。GPU–NPU 精度按用户要求未执行。

[报告](../03-算子交付/MinPMaskFwdOp/验收报告.md) · [性能记录](../03-算子交付/MinPMaskFwdOp/perf/)

### [MLADecodeWithKVCacheFwdOp](../03-算子交付/MLADecodeWithKVCacheFwdOp/) · liqianrui

NPU 正确性已通过；历史 MFU 48.83%（非正式复测）未达 90%，锁频条件缺失；GPU 精度按用户要求未执行。

[报告](../03-算子交付/MLADecodeWithKVCacheFwdOp/验收报告.md) · [性能记录](../03-算子交付/MLADecodeWithKVCacheFwdOp/perf/)

### [MLADenseBwdOp](../03-算子交付/MLADenseBwdOp/) · lvpanhao

① 硬件/容量限制：L0B 单版本 36,864 B，双缓冲 73,728 B > 65,536 B；每块固定开销 ~5.2 µs；perf9 参数/tiling 两轮无改进。 见验收报告 §3。

[报告](../03-算子交付/MLADenseBwdOp/验收报告.md) · [性能记录](../03-算子交付/MLADenseBwdOp/perf/)

### [MLAPagedFwdOp](../03-算子交付/MLAPagedFwdOp/) · fanfangfei

每 tile 3445 拍的跨单元握手（DMA 只占 359 拍）；且 tasks=128 恒为 2 的幂、28=4×7 ⇒ 8.57% 波次浪费在数学上不可回收。

[报告](../03-算子交付/MLAPagedFwdOp/验收报告.md) · [性能记录](../03-算子交付/MLAPagedFwdOp/perf/)

### [MLAVarlenBwdOp](../03-算子交付/MLAVarlenBwdOp/) · lvpanhao

① 结构限制：perf9 用第三块 L0A a_p 解耦 pT 的 WAR，mixed −10.7%（216.6→193.4 ms）、8x4k −8.8%（96.4→87.9 ms）、kimi −10.3%；R 仍受 L0B 每半体 3 次 b_hi fill 的 WAR 限制，L0A/L0B 各剩 4,096 B。见验收报告 §3。

[报告](../03-算子交付/MLAVarlenBwdOp/验收报告.md) · [性能记录](../03-算子交付/MLAVarlenBwdOp/perf/)

### [MoEGroupedGemmFP8FwdOp](../03-算子交付/MoEGroupedGemmFP8FwdOp/) · liqianrui

正确性验证通过；有效 token 稀疏及分组缩放限制 MFU，未达 90%；GPU–NPU 精度对照按要求未执行

[报告](../03-算子交付/MoEGroupedGemmFP8FwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEGroupedGemmFP8FwdOp/perf/)

### [MoEGroupedGemmFwdOp](../03-算子交付/MoEGroupedGemmFwdOp/) · wangyikang

MFU 逐 case 算术平均 21.98% < 90%（17 例中 0 例达标）；全部用例受权重搬运/带宽及尾处理/调度限制，decode 权重带宽尤其明显（参考 MBU 算术平均 89.30%）；无 GPU 持平证据。

[报告](../03-算子交付/MoEGroupedGemmFwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEGroupedGemmFwdOp/perf/)

### [NSACompressedVarlenFwdOp](../03-算子交付/NSACompressedVarlenFwdOp/) · liqianrui

MFU 未达到 other 90%；缺同输入 GPU 输出精度证据，公开 GPU 性能参考也快于当前 NPU。

[报告](../03-算子交付/NSACompressedVarlenFwdOp/验收报告.md) · [性能记录](../03-算子交付/NSACompressedVarlenFwdOp/perf/)

### [NSAVarlenFwdOp](../03-算子交付/NSAVarlenFwdOp/) · fanfangfei

剩 373 ns/pair 的跨单元流水链（~94 条 flag/pair）；且 AI=112 < 脊线 237.6 ⇒ 这个 case 本身访存受限，2.01 GFLOP 太小、cube 永远跑不满。

[报告](../03-算子交付/NSAVarlenFwdOp/验收报告.md) · [性能记录](../03-算子交付/NSAVarlenFwdOp/perf/)

### [SelectiveScanFwdOp](../03-算子交付/SelectiveScanFwdOp/) · fanfangfei

15 条向量指令 / 2 个 gather 已贴在实测 fp32 发射率 3.09 T/s（不是理论 5.9），而 90% MBU 需 19.25 TFLOP/s ⇒ 物理上差 6.2 倍。

[报告](../03-算子交付/SelectiveScanFwdOp/验收报告.md) · [性能记录](../03-算子交付/SelectiveScanFwdOp/perf/)

### [SSDChunkCumsumFwdOp](../03-算子交付/SSDChunkCumsumFwdOp/) · liqianrui

MFU 未达 >90%；GPU 精度对比按本次范围未执行，H200 使用官方发布数据；NPU Event 与 GPU CUPTI 计时范围不同，未申请豁免。

[报告](../03-算子交付/SSDChunkCumsumFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDChunkCumsumFwdOp/perf/)

### [SSDChunkStateFwdOp](../03-算子交付/SSDChunkStateFwdOp/) · liqianrui

NPU 本地正确性与精度通过；性能 MFU 23.71%–37.70%，未达到 other 类 90% 目标。

[报告](../03-算子交付/SSDChunkStateFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDChunkStateFwdOp/perf/)

### [SSDStatePassingFwdOp](../03-算子交付/SSDStatePassingFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 82.38% < 90%；主路径 95.17%，差距来自 4×1.3B 固定发射/DMA 与 flat 尾核不均

[报告](../03-算子交付/SSDStatePassingFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDStatePassingFwdOp/perf/)

### [TopPMaskFwdOp](../03-算子交付/TopPMaskFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 19.69% < 90%；每行 3～4 遍全词表扫描+逐位门禁，实际流量 2～4× 理想下限

[报告](../03-算子交付/TopPMaskFwdOp/验收报告.md) · [性能记录](../03-算子交付/TopPMaskFwdOp/perf/)

## 申报豁免 · 32 项

### [AddFwdOp](../03-算子交付/AddFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 144.63% ≥ 90%，按 MBU 判据豁免达标；逻辑 MBU>100% 因输出写被 L2 吸收

[报告](../03-算子交付/AddFwdOp/验收报告.md) · [性能记录](../03-算子交付/AddFwdOp/perf/)

### [DeltaNetFwdOp](../03-算子交付/DeltaNetFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/DeltaNetFwdOp/验收报告.md) · [性能记录](../03-算子交付/DeltaNetFwdOp/perf/)

### [EngramDecodeFwdOp](../03-算子交付/EngramDecodeFwdOp/) · lvpanhao

② 时延：T_op 5.7–8.9 µs，1–2 次 launch；同码重测即可漂移 ±7%，单臂 3 次中位仍会给出 2–4% 假差异；1 轮无收益。 见验收报告 §3。

[报告](../03-算子交付/EngramDecodeFwdOp/验收报告.md) · [性能记录](../03-算子交付/EngramDecodeFwdOp/perf/)

### [EngramGateConvBwdOp](../03-算子交付/EngramGateConvBwdOp/) · lvpanhao

② 算法/容量：s96 13.2 µs，目标 11.8 差 9%；L1 10.4 µs 中 vec 6.23 µs = 12 行 × 0.52 µs；RC=6 是 one-wave 最优且 RC=8 需 250,368×1.1 > 253,952 B 被 UB 拒；无 T.Parallel 可加宽；剩余 1.2 µs 需减少每元素指令或去掉一次 launch（跨块归约未认证）。 见验收报告 §3。

[报告](../03-算子交付/EngramGateConvBwdOp/验收报告.md) · [性能记录](../03-算子交付/EngramGateConvBwdOp/perf/)

### [EngramGateConvFwdOp](../03-算子交付/EngramGateConvFwdOp/) · lvpanhao

② 算法/时延：s96 8.07 µs，MBU 17.2%；无 T.Parallel 可加宽，fp32 lane 上限 64，RC=6 是 one-wave + UB 上限；perf4 的剩余指令密度候选全部 inapplicable/already optimal（blocked）。 见验收报告 §3。

[报告](../03-算子交付/EngramGateConvFwdOp/验收报告.md) · [性能记录](../03-算子交付/EngramGateConvFwdOp/perf/)

### [FFTC2CFwdOp](../03-算子交付/FFTC2CFwdOp/) · duanyingjun

roofline 上限 0.99–2.65% < 90%；迁移实现与库内一致，按豁免路径提交。

[报告](../03-算子交付/FFTC2CFwdOp/验收报告.md) · [性能记录](../03-算子交付/FFTC2CFwdOp/perf/)

### [FP8QuantPerTokenGroupFwdOp](../03-算子交付/FP8QuantPerTokenGroupFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/FP8QuantPerTokenGroupFwdOp/验收报告.md) · [性能记录](../03-算子交付/FP8QuantPerTokenGroupFwdOp/perf/)

### [FusedMoESharedExpertFwdOp](../03-算子交付/FusedMoESharedExpertFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/FusedMoESharedExpertFwdOp/验收报告.md) · [性能记录](../03-算子交付/FusedMoESharedExpertFwdOp/perf/)

### [FusedTopKFwdOp](../03-算子交付/FusedTopKFwdOp/) · duanyingjun

发射地板 ~20–27 µs + roofline 上限 3.8%，90% 不可达；实现已到局部最优，按豁免路径提交。

[报告](../03-算子交付/FusedTopKFwdOp/验收报告.md) · [性能记录](../03-算子交付/FusedTopKFwdOp/perf/)

### [GDNFwdOp](../03-算子交付/GDNFwdOp/) · duanyingjun

roofline 上限 58.9% < 80% 达标线；相对库内实现 A/B 1.11–1.43×（≥1.0×），按豁免路径提交。

[报告](../03-算子交付/GDNFwdOp/验收报告.md) · [性能记录](../03-算子交付/GDNFwdOp/perf/)

### [GLAChunkFwdOp](../03-算子交付/GLAChunkFwdOp/) · duanyingjun

roofline 上限 14.95% < 80% 达标线；相对库内实现 A/B 1.56×（≥1.0×），按豁免路径提交。

[报告](../03-算子交付/GLAChunkFwdOp/验收报告.md) · [性能记录](../03-算子交付/GLAChunkFwdOp/perf/)

### [GLAFwdOp](../03-算子交付/GLAFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/GLAFwdOp/验收报告.md) · [性能记录](../03-算子交付/GLAFwdOp/perf/)

### [GLARecurrentFwdOp](../03-算子交付/GLARecurrentFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 90.11%（3 组会话）/90.20%（收口单次）≥ 90%，按 MBU 判据豁免达标

[报告](../03-算子交付/GLARecurrentFwdOp/验收报告.md) · [性能记录](../03-算子交付/GLARecurrentFwdOp/perf/)

### [GQADenseFwdOp](../03-算子交付/GQADenseFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/GQADenseFwdOp/验收报告.md) · [性能记录](../03-算子交付/GQADenseFwdOp/perf/)

### [GQADenseWithLSEFwdOp](../03-算子交付/GQADenseWithLSEFwdOp/) · duanyingjun

roofline 允许 90% 但本 SIMD 表达下 long 已接近当前 AIC 下限：12-17 显式 L0A/L0B 操作数（MTE1/MAC 重叠）+ vci/vcmps 轻量 causal mask（vis_base 提升）+ Q 拷贝任务级 + unmasked softmax 不回写 + 首 PV 直写 acc + group>=4 pb4 把 long/70b/mha 推到 60.1–62.1%、short 26.9–29.1%、6 例平均 49.95%（11-30 基线 39.5%，12-16 41.4%）；剩余主要是 softmax 暴露与跨核同步气泡；90% 不可达（28 核样片实测 matmul 上限 ~85.5%）；库内 tuned packed 数据流 11-24 实测错误、无可比基线，按豁免路径提交并如实标注 GPU 对比待补。

[报告](../03-算子交付/GQADenseWithLSEFwdOp/验收报告.md) · [性能记录](../03-算子交付/GQADenseWithLSEFwdOp/perf/)

### [IndexedExpertMLPFwdOp](../03-算子交付/IndexedExpertMLPFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/IndexedExpertMLPFwdOp/验收报告.md) · [性能记录](../03-算子交付/IndexedExpertMLPFwdOp/perf/)

### [MHCPreFwdOp](../03-算子交付/MHCPreFwdOp/) · duanyingjun

发射地板（空 kernel ≈7 µs）与 roofline 上限（0.27–0.95%）共同决定 90% 不可达；设备时延已贴近地板，按豁免路径提交。

[报告](../03-算子交付/MHCPreFwdOp/验收报告.md) · [性能记录](../03-算子交付/MHCPreFwdOp/perf/)

### [MLAVarlenFwdOp](../03-算子交付/MLAVarlenFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/MLAVarlenFwdOp/验收报告.md) · [性能记录](../03-算子交付/MLAVarlenFwdOp/perf/)

### [MoEExpertMLPFwdOp](../03-算子交付/MoEExpertMLPFwdOp/) · guoyihua

访存/权重流受限型；v3 净冷 MBU 92.47%（3 组会话）≥ 90%，按 MBU 判据豁免达标

[报告](../03-算子交付/MoEExpertMLPFwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEExpertMLPFwdOp/perf/)

### [MoEPermuteAlignFwdOp](../03-算子交付/MoEPermuteAlignFwdOp/) · lvpanhao

② 算法/时延：纯索引数组无 FLOPs，2–3 次 launch 地板支配；perf6 把 t4096 −5~−9%、t512 −3~−9%，t1/t32 在交错 A/B 下 |Δ|≤1.3%。 见验收报告 §3。

[报告](../03-算子交付/MoEPermuteAlignFwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEPermuteAlignFwdOp/perf/)

### [MoEPostPermuteFwdOp](../03-算子交付/MoEPostPermuteFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/MoEPostPermuteFwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEPostPermuteFwdOp/perf/)

### [MoEPrePermuteFwdOp](../03-算子交付/MoEPrePermuteFwdOp/) · duanyingjun

MFU 无定义（flops=0），判据为 MBU/时延；设备 MBU 88–92%，对外时延受发射地板限制，按豁免路径提交。

[报告](../03-算子交付/MoEPrePermuteFwdOp/验收报告.md) · [性能记录](../03-算子交付/MoEPrePermuteFwdOp/perf/)

### [NSATopKVarlenFwdOp](../03-算子交付/NSATopKVarlenFwdOp/) · duanyingjun

roofline 随用例 16.6%–100%；long-context 7.31%（22.1 TFLOP/s）距 90% 11.6×，属实现差距；库内无同口径 GPU 基线，按豁免路径提交并标注待补。

[报告](../03-算子交付/NSATopKVarlenFwdOp/验收报告.md) · [性能记录](../03-算子交付/NSATopKVarlenFwdOp/perf/)

### [PagedKVCacheGatherFwdOp](../03-算子交付/PagedKVCacheGatherFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 92.26%（3 组会话）≥ 90%，按 MBU 判据豁免达标

[报告](../03-算子交付/PagedKVCacheGatherFwdOp/验收报告.md) · [性能记录](../03-算子交付/PagedKVCacheGatherFwdOp/perf/)

### [PagedKVCacheWriteFwdOp](../03-算子交付/PagedKVCacheWriteFwdOp/) · lvpanhao

② 访存/契约：prefill MBU 130%（实测 1:1 混合带宽 ~2.0–2.15 TB/s，超名义 1.6）；decode 2.1–2.5 µs 是 launch 地板；fp8 14.5 µs 受精确 clamp 2.56 µs（torch 语义契约）限制。 见验收报告 §3。

[报告](../03-算子交付/PagedKVCacheWriteFwdOp/验收报告.md) · [性能记录](../03-算子交付/PagedKVCacheWriteFwdOp/perf/)

### [RoPEFwdOp](../03-算子交付/RoPEFwdOp/) · lvpanhao

② 算法/形态：4 个 case MBU 90.6–92.6% 已达标；phi 88.2% 差 0.13 µs 到 90%（gather 0.57 + rotate 曝光 0.33）；decode 14–18% 受 launch 地板；perf10 5 候选+4 方向未过噪声门槛（plateau）。 见验收报告 §3。

[报告](../03-算子交付/RoPEFwdOp/验收报告.md) · [性能记录](../03-算子交付/RoPEFwdOp/perf/)

### [SamplingFromProbsFwdOp](../03-算子交付/SamplingFromProbsFwdOp/) · duanyingjun

MFU 由 AI 0.25 决定（上限 0.13%）；MBU 65.5%/83.9%（events/cont）。12-14：parts 双累加链+64 KB DMA+3 级流水、select lazy、host 快速派发；同进程 A/B 相对 12-11 版 cont 几何平均 1.28×，累计相对库内移植版约 1.83×，7/7 输出逐 bit 相同，按豁免路径提交。

[报告](../03-算子交付/SamplingFromProbsFwdOp/验收报告.md) · [性能记录](../03-算子交付/SamplingFromProbsFwdOp/perf/)

### [SSDChunkCouplingFwdOp](../03-算子交付/SSDChunkCouplingFwdOp/) · lvpanhao

② 带宽限制：3 次中位 grouped MBU 134.1%（35.2 µs、2.145 TB/s，报告注记混合峰值 2.0–2.15 TB/s）；2p7b 71.5%（同窗口受控 A/B −4.24%，生产方差大）；780m 51.0%（perf10 组合双缓冲）；perf13 grouped 再 −8.87%（persistent SimdVF+zh16）；GPU 对照待补。 见验收报告 §3。

[报告](../03-算子交付/SSDChunkCouplingFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDChunkCouplingFwdOp/perf/)

### [SSDChunkScanFwdOp](../03-算子交付/SSDChunkScanFwdOp/) · duanyingjun

roofline 上限 32.6% < 80% 达标线；相对库内实现 A/B 8.02×（≥1.0×），按豁免路径提交。

[报告](../03-算子交付/SSDChunkScanFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDChunkScanFwdOp/perf/)

### [SSDRecurrentFwdOp](../03-算子交付/SSDRecurrentFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/SSDRecurrentFwdOp/验收报告.md) · [性能记录](../03-算子交付/SSDRecurrentFwdOp/perf/)

### [TopKMaskFwdOp](../03-算子交付/TopKMaskFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/TopKMaskFwdOp/验收报告.md) · [性能记录](../03-算子交付/TopKMaskFwdOp/perf/)

### [TopKTopPMaskFwdOp](../03-算子交付/TopKTopPMaskFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../03-算子交付/TopKTopPMaskFwdOp/验收报告.md) · [性能记录](../03-算子交付/TopKTopPMaskFwdOp/perf/)

<!-- NONCOMPLIANT_END -->

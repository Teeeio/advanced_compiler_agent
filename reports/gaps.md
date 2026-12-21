# 未达标与豁免清单

[全部算子](README.md) · [性能依据](../docs/acceptance/metrics.md)

按清单申报分组，保留原始原因。申报豁免需另查同输入、同形状和同类型的 GPU 持平证据。本页不判定审批结果。由 [generate_index.py](../scripts/validation/generate_index.py) 生成。

<!-- NONCOMPLIANT_START -->
## 未达标 · 36 项

### [AmaxFwdOp](../operators/AmaxFwdOp/) · wangyikang

MBU 逐 case 算术平均 66.35% < 90%（5 例中 1 例达标）；大形状贴带宽下限，小输出形状走 torch.amax 受启动开销限制；无 GPU 持平证据。

[报告](../operators/AmaxFwdOp/验收报告.md) · [性能记录](../operators/AmaxFwdOp/perf/)

### [CausalConv1dFwdOp](../operators/CausalConv1dFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 60.84% < 90%；瓶颈是向量依赖链/32 寄存器，不是 HBM 总带宽

[报告](../operators/CausalConv1dFwdOp/验收报告.md) · [性能记录](../operators/CausalConv1dFwdOp/perf/)

### [ChainSpeculativeSamplingFwdOp](../operators/ChainSpeculativeSamplingFwdOp/) · lvpanhao

③ 算法/契约：逐位一致（26/26 bit-exact）冻结 element→lane；locate 是严格 fold-left 前缀，两路/树形会破坏逐位；fold 已从 690→196 cycles/步。 见验收报告 §3。

[报告](../operators/ChainSpeculativeSamplingFwdOp/验收报告.md) · [性能记录](../operators/ChainSpeculativeSamplingFwdOp/perf/)

### [Conv2dFwdOp](../operators/Conv2dFwdOp/) · liqianrui

Device profiling ret=35: formal device time unavailable; Event MFU is reference-only and below 80%; H200 reference covers 27/31 cases with a different timing scope

[报告](../operators/Conv2dFwdOp/验收报告.md) · [性能记录](../operators/Conv2dFwdOp/perf/)

### [DeltaNetChunkBwdOp](../operators/DeltaNetChunkBwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 约 24.9% < 90%；递推段逐块串行同步链与三段硬边界，带宽未饱和

[报告](../operators/DeltaNetChunkBwdOp/验收报告.md) · [性能记录](../operators/DeltaNetChunkBwdOp/perf/)

### [DeltaNetChunkFwdOp](../operators/DeltaNetChunkFwdOp/) · fanfangfei

34816 个 64³ 积 × 1.24 µs 的握手税（纯算术地板只需 39 ns/积，握手税 21.6×）+ walk 256 步 × 8 段串行。

[报告](../operators/DeltaNetChunkFwdOp/验收报告.md) · [性能记录](../operators/DeltaNetChunkFwdOp/perf/)

### [DeltaNetRecurrentFwdOp](../operators/DeltaNetRecurrentFwdOp/) · wangyikang

MBU 逐 case 算术平均 56.66% < 90%（8 例中 3 例达标）；小批量与中等网格受固定启动开销及 56 核调度限制，b8-h32/h48/h64 已达标；无 GPU 持平证据。

[报告](../operators/DeltaNetRecurrentFwdOp/验收报告.md) · [性能记录](../operators/DeltaNetRecurrentFwdOp/perf/)

### [DSAPagedFwdOp](../operators/DSAPagedFwdOp/) · guoyihua

计算受限型；v3 净冷 MFU 23.5427% < 90%；向量段与矩阵段串行、缓冲无法双缓冲、工具链不支持重叠

[报告](../operators/DSAPagedFwdOp/验收报告.md) · [性能记录](../operators/DSAPagedFwdOp/perf/)

### [FP8LightningIndexerFwdOp](../operators/FP8LightningIndexerFwdOp/) · liqianrui

C18 聚合 MFU 59.44%，未全部达到 other 类 90%；GPU 精度按用户要求未运行，平台默认频率采样不作正式锁频验收。

[报告](../operators/FP8LightningIndexerFwdOp/验收报告.md) · [性能记录](../operators/FP8LightningIndexerFwdOp/perf/)

### [FusedMoEExpertsFwdOp](../operators/FusedMoEExpertsFwdOp/) · wangyikang

MFU 逐 case 算术平均 27.59% < 90%（11 例中 0 例达标）；decode 受权重带宽限制，预填受组 GEMM 权重搬运与激活尾处理限制；无 GPU 持平证据。

[报告](../operators/FusedMoEExpertsFwdOp/验收报告.md) · [性能记录](../operators/FusedMoEExpertsFwdOp/perf/)

### [FusedMoEFwdOp](../operators/FusedMoEFwdOp/) · wangyikang

MFU 逐 case 算术平均 21.11% < 90%（12 例中 0 例达标）；decode 受权重带宽限制，预填受权重搬运、路由前后处理与激活尾处理限制；无 GPU 持平证据。

[报告](../operators/FusedMoEFwdOp/验收报告.md) · [性能记录](../operators/FusedMoEFwdOp/perf/)

### [GemmFwdOp](../operators/GemmFwdOp/) · wangyikang

MFU 逐 case 算术平均 47.84% < 90%（20 例中 6 例达标）；大预填形状已达标；decode/小 M 形状受权重带宽与启动开销限制；无 GPU 持平证据。

[报告](../operators/GemmFwdOp/验收报告.md) · [性能记录](../operators/GemmFwdOp/perf/)

### [GLAChunkBwdOp](../operators/GLAChunkBwdOp/) · wangyikang

MBU 逐 case 算术平均 7.44% < 90%（8 例中 0 例达标）；256 步串行 chunk 扫描与 BMM/尾处理结构限制，声明字节有效带宽低；无 GPU 持平证据。

[报告](../operators/GLAChunkBwdOp/验收报告.md) · [性能记录](../operators/GLAChunkBwdOp/perf/)

### [GQABwdOp](../operators/GQABwdOp/) · wangyikang

MFU 逐 case 算术平均 3.93% < 90%（16 例中 0 例达标）；短例库路径与长例 in-tree 反向结构的向量/布局/逐元素开销主导；无 GPU 持平证据。

[报告](../operators/GQABwdOp/验收报告.md) · [性能记录](../operators/GQABwdOp/perf/)

### [GQADenseBwdOp](../operators/GQADenseBwdOp/) · liqianrui

MFU 62.22% 未达 90%；H200 公开结果仅覆盖 8 个 BF16 用例，未满足全部用例持平；本轮为未锁频诊断采样。

[报告](../operators/GQADenseBwdOp/验收报告.md) · [性能记录](../operators/GQADenseBwdOp/perf/)

### [GQAPagedFwdOp](../operators/GQAPagedFwdOp/) · fanfangfei

MFU 49.45% 距 80% 仍差 1.62 倍：aiv/aic=2.28 说明向量侧已成主墙，而 M=256 需 128 KiB L0A（L0A 仅 64 KiB，实测设备 trap）、L0C 累加器跨 stage 被编译器禁止、KT=64 的收益只落在 AIC 侧。

[报告](../operators/GQAPagedFwdOp/验收报告.md) · [性能记录](../operators/GQAPagedFwdOp/perf/)

### [GQAVarlenFwdOp](../operators/GQAVarlenFwdOp/) · fanfangfei

cube（1.0836 ms）与向量体（1.2256 ms）已完全重叠到 1.4337 ms，向量体已贴 0.6 拍/条的硬件发射率，只剩每 tile ~330 周期的 fixpipe 串行段，要动它需要更粗的跨单元同步粒度。

[报告](../operators/GQAVarlenFwdOp/验收报告.md) · [性能记录](../operators/GQAVarlenFwdOp/perf/)

### [HadamardTransformFwdOp](../operators/HadamardTransformFwdOp/) · wangyikang

MBU 逐 case 算术平均 76.44% < 90%（7 例中 1 例达标）；预填大形状接近带宽上限，decode 小形状受启动/发射固定开销限制；无 GPU 持平证据。

[报告](../operators/HadamardTransformFwdOp/验收报告.md) · [性能记录](../operators/HadamardTransformFwdOp/perf/)

### [KDAFwdOp](../operators/KDAFwdOp/) · liqianrui

MFU 未达 other 90% 标准；正确性和精度本次按用户范围未重测

[报告](../operators/KDAFwdOp/验收报告.md) · [性能记录](../operators/KDAFwdOp/perf/)

### [Mamba2FwdOp](../operators/Mamba2FwdOp/) · fanfangfei

CB/Cp 的 63× 读放大（327 MB 读 / 5.2 MB 唯一，占 59% 的 DMA），三条复用路径全封（Z3 预算 130.5 > 118 KB、G=2 实测 +27 µs、降 bm 的交换比 1:1.8）。

[报告](../operators/Mamba2FwdOp/验收报告.md) · [性能记录](../operators/Mamba2FwdOp/perf/)

### [MHADecodePagedWithKVCacheFwdOp](../operators/MHADecodePagedWithKVCacheFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 79.33% < 90%；b16 96.44% 贴墙，小用例受启动/波次地板限制

[报告](../operators/MHADecodePagedWithKVCacheFwdOp/验收报告.md) · [性能记录](../operators/MHADecodePagedWithKVCacheFwdOp/perf/)

### [MHCPostFwdOp](../operators/MHCPostFwdOp/) · guoyihua

极小访存/时延型；v3 净冷 MBU 4.04% < 90%；launch floor 主导，实际搬运量极小

[报告](../operators/MHCPostFwdOp/验收报告.md) · [性能记录](../operators/MHCPostFwdOp/perf/)

### [MinPMaskFwdOp](../operators/MinPMaskFwdOp/) · liqianrui

MFU 未达到 90%；H200 公开参考仅 3/7 项 NPU 不慢于 GPU，未满足整体性能豁免。GPU–NPU 精度按用户要求未执行。

[报告](../operators/MinPMaskFwdOp/验收报告.md) · [性能记录](../operators/MinPMaskFwdOp/perf/)

### [MLADecodeWithKVCacheFwdOp](../operators/MLADecodeWithKVCacheFwdOp/) · liqianrui

NPU 正确性已通过；历史 MFU 48.83%（非正式复测）未达 90%，锁频条件缺失；GPU 精度按用户要求未执行。

[报告](../operators/MLADecodeWithKVCacheFwdOp/验收报告.md) · [性能记录](../operators/MLADecodeWithKVCacheFwdOp/perf/)

### [MLADenseBwdOp](../operators/MLADenseBwdOp/) · lvpanhao

① 硬件/容量限制：L0B 单版本 36,864 B，双缓冲 73,728 B > 65,536 B；每块固定开销 ~5.2 µs；perf9 参数/tiling 两轮无改进。 见验收报告 §3。

[报告](../operators/MLADenseBwdOp/验收报告.md) · [性能记录](../operators/MLADenseBwdOp/perf/)

### [MLAPagedFwdOp](../operators/MLAPagedFwdOp/) · fanfangfei

每 tile 3445 拍的跨单元握手（DMA 只占 359 拍）；且 tasks=128 恒为 2 的幂、28=4×7 ⇒ 8.57% 波次浪费在数学上不可回收。

[报告](../operators/MLAPagedFwdOp/验收报告.md) · [性能记录](../operators/MLAPagedFwdOp/perf/)

### [MLAVarlenBwdOp](../operators/MLAVarlenBwdOp/) · lvpanhao

① 结构限制：perf9 用第三块 L0A a_p 解耦 pT 的 WAR，mixed −10.7%（216.6→193.4 ms）、8x4k −8.8%（96.4→87.9 ms）、kimi −10.3%；R 仍受 L0B 每半体 3 次 b_hi fill 的 WAR 限制，L0A/L0B 各剩 4,096 B。见验收报告 §3。

[报告](../operators/MLAVarlenBwdOp/验收报告.md) · [性能记录](../operators/MLAVarlenBwdOp/perf/)

### [MoEGroupedGemmFP8FwdOp](../operators/MoEGroupedGemmFP8FwdOp/) · liqianrui

正确性验证通过；有效 token 稀疏及分组缩放限制 MFU，未达 90%；GPU–NPU 精度对照按要求未执行

[报告](../operators/MoEGroupedGemmFP8FwdOp/验收报告.md) · [性能记录](../operators/MoEGroupedGemmFP8FwdOp/perf/)

### [MoEGroupedGemmFwdOp](../operators/MoEGroupedGemmFwdOp/) · wangyikang

MFU 逐 case 算术平均 21.98% < 90%（17 例中 0 例达标）；全部用例受权重搬运/带宽及尾处理/调度限制，decode 权重带宽尤其明显（参考 MBU 算术平均 89.30%）；无 GPU 持平证据。

[报告](../operators/MoEGroupedGemmFwdOp/验收报告.md) · [性能记录](../operators/MoEGroupedGemmFwdOp/perf/)

### [NSACompressedVarlenFwdOp](../operators/NSACompressedVarlenFwdOp/) · liqianrui

MFU 未达到 other 90%；缺同输入 GPU 输出精度证据，公开 GPU 性能参考也快于当前 NPU。

[报告](../operators/NSACompressedVarlenFwdOp/验收报告.md) · [性能记录](../operators/NSACompressedVarlenFwdOp/perf/)

### [NSAVarlenFwdOp](../operators/NSAVarlenFwdOp/) · fanfangfei

剩 373 ns/pair 的跨单元流水链（~94 条 flag/pair）；且 AI=112 < 脊线 237.6 ⇒ 这个 case 本身访存受限，2.01 GFLOP 太小、cube 永远跑不满。

[报告](../operators/NSAVarlenFwdOp/验收报告.md) · [性能记录](../operators/NSAVarlenFwdOp/perf/)

### [SelectiveScanFwdOp](../operators/SelectiveScanFwdOp/) · fanfangfei

15 条向量指令 / 2 个 gather 已贴在实测 fp32 发射率 3.09 T/s（不是理论 5.9），而 90% MBU 需 19.25 TFLOP/s ⇒ 物理上差 6.2 倍。

[报告](../operators/SelectiveScanFwdOp/验收报告.md) · [性能记录](../operators/SelectiveScanFwdOp/perf/)

### [SSDChunkCumsumFwdOp](../operators/SSDChunkCumsumFwdOp/) · liqianrui

MFU 未达 >90%；GPU 精度对比按本次范围未执行，H200 使用官方发布数据；NPU Event 与 GPU CUPTI 计时范围不同，未申请豁免。

[报告](../operators/SSDChunkCumsumFwdOp/验收报告.md) · [性能记录](../operators/SSDChunkCumsumFwdOp/perf/)

### [SSDChunkStateFwdOp](../operators/SSDChunkStateFwdOp/) · liqianrui

NPU 本地正确性与精度通过；性能 MFU 23.71%–37.70%，未达到 other 类 90% 目标。

[报告](../operators/SSDChunkStateFwdOp/验收报告.md) · [性能记录](../operators/SSDChunkStateFwdOp/perf/)

### [SSDStatePassingFwdOp](../operators/SSDStatePassingFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 82.38% < 90%；主路径 95.17%，差距来自 4×1.3B 固定发射/DMA 与 flat 尾核不均

[报告](../operators/SSDStatePassingFwdOp/验收报告.md) · [性能记录](../operators/SSDStatePassingFwdOp/perf/)

### [TopPMaskFwdOp](../operators/TopPMaskFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 19.69% < 90%；每行 3～4 遍全词表扫描+逐位门禁，实际流量 2～4× 理想下限

[报告](../operators/TopPMaskFwdOp/验收报告.md) · [性能记录](../operators/TopPMaskFwdOp/perf/)

## 申报豁免 · 32 项

### [AddFwdOp](../operators/AddFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 144.63% ≥ 90%，按 MBU 判据豁免达标；逻辑 MBU>100% 因输出写被 L2 吸收

[报告](../operators/AddFwdOp/验收报告.md) · [性能记录](../operators/AddFwdOp/perf/)

### [DeltaNetFwdOp](../operators/DeltaNetFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/DeltaNetFwdOp/验收报告.md) · [性能记录](../operators/DeltaNetFwdOp/perf/)

### [EngramDecodeFwdOp](../operators/EngramDecodeFwdOp/) · lvpanhao

② 时延：T_op 5.7–8.9 µs，1–2 次 launch；同码重测即可漂移 ±7%，单臂 3 次中位仍会给出 2–4% 假差异；1 轮无收益。 见验收报告 §3。

[报告](../operators/EngramDecodeFwdOp/验收报告.md) · [性能记录](../operators/EngramDecodeFwdOp/perf/)

### [EngramGateConvBwdOp](../operators/EngramGateConvBwdOp/) · lvpanhao

② 算法/容量：s96 13.2 µs，目标 11.8 差 9%；L1 10.4 µs 中 vec 6.23 µs = 12 行 × 0.52 µs；RC=6 是 one-wave 最优且 RC=8 需 250,368×1.1 > 253,952 B 被 UB 拒；无 T.Parallel 可加宽；剩余 1.2 µs 需减少每元素指令或去掉一次 launch（跨块归约未认证）。 见验收报告 §3。

[报告](../operators/EngramGateConvBwdOp/验收报告.md) · [性能记录](../operators/EngramGateConvBwdOp/perf/)

### [EngramGateConvFwdOp](../operators/EngramGateConvFwdOp/) · lvpanhao

② 算法/时延：s96 8.07 µs，MBU 17.2%；无 T.Parallel 可加宽，fp32 lane 上限 64，RC=6 是 one-wave + UB 上限；perf4 的剩余指令密度候选全部 inapplicable/already optimal（blocked）。 见验收报告 §3。

[报告](../operators/EngramGateConvFwdOp/验收报告.md) · [性能记录](../operators/EngramGateConvFwdOp/perf/)

### [FFTC2CFwdOp](../operators/FFTC2CFwdOp/) · duanyingjun

roofline 上限 0.99–2.65% < 90%；迁移实现与库内一致，按豁免路径提交。

[报告](../operators/FFTC2CFwdOp/验收报告.md) · [性能记录](../operators/FFTC2CFwdOp/perf/)

### [FP8QuantPerTokenGroupFwdOp](../operators/FP8QuantPerTokenGroupFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/FP8QuantPerTokenGroupFwdOp/验收报告.md) · [性能记录](../operators/FP8QuantPerTokenGroupFwdOp/perf/)

### [FusedMoESharedExpertFwdOp](../operators/FusedMoESharedExpertFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/FusedMoESharedExpertFwdOp/验收报告.md) · [性能记录](../operators/FusedMoESharedExpertFwdOp/perf/)

### [FusedTopKFwdOp](../operators/FusedTopKFwdOp/) · duanyingjun

发射地板 ~20–27 µs + roofline 上限 3.8%，90% 不可达；实现已到局部最优，按豁免路径提交。

[报告](../operators/FusedTopKFwdOp/验收报告.md) · [性能记录](../operators/FusedTopKFwdOp/perf/)

### [GDNFwdOp](../operators/GDNFwdOp/) · duanyingjun

roofline 上限 58.9% < 80% 达标线；相对库内实现 A/B 1.11–1.43×（≥1.0×），按豁免路径提交。

[报告](../operators/GDNFwdOp/验收报告.md) · [性能记录](../operators/GDNFwdOp/perf/)

### [GLAChunkFwdOp](../operators/GLAChunkFwdOp/) · duanyingjun

roofline 上限 14.95% < 80% 达标线；相对库内实现 A/B 1.56×（≥1.0×），按豁免路径提交。

[报告](../operators/GLAChunkFwdOp/验收报告.md) · [性能记录](../operators/GLAChunkFwdOp/perf/)

### [GLAFwdOp](../operators/GLAFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/GLAFwdOp/验收报告.md) · [性能记录](../operators/GLAFwdOp/perf/)

### [GLARecurrentFwdOp](../operators/GLARecurrentFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 90.11%（3 组会话）/90.20%（收口单次）≥ 90%，按 MBU 判据豁免达标

[报告](../operators/GLARecurrentFwdOp/验收报告.md) · [性能记录](../operators/GLARecurrentFwdOp/perf/)

### [GQADenseFwdOp](../operators/GQADenseFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/GQADenseFwdOp/验收报告.md) · [性能记录](../operators/GQADenseFwdOp/perf/)

### [GQADenseWithLSEFwdOp](../operators/GQADenseWithLSEFwdOp/) · duanyingjun

roofline 允许 90% 但本 SIMD 表达下 long 已接近当前 AIC 下限：12-17 显式 L0A/L0B 操作数（MTE1/MAC 重叠）+ vci/vcmps 轻量 causal mask（vis_base 提升）+ Q 拷贝任务级 + unmasked softmax 不回写 + 首 PV 直写 acc + group>=4 pb4 把 long/70b/mha 推到 60.1–62.1%、short 26.9–29.1%、6 例平均 49.95%（11-30 基线 39.5%，12-16 41.4%）；剩余主要是 softmax 暴露与跨核同步气泡；90% 不可达（28 核样片实测 matmul 上限 ~85.5%）；库内 tuned packed 数据流 11-24 实测错误、无可比基线，按豁免路径提交并如实标注 GPU 对比待补。

[报告](../operators/GQADenseWithLSEFwdOp/验收报告.md) · [性能记录](../operators/GQADenseWithLSEFwdOp/perf/)

### [IndexedExpertMLPFwdOp](../operators/IndexedExpertMLPFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/IndexedExpertMLPFwdOp/验收报告.md) · [性能记录](../operators/IndexedExpertMLPFwdOp/perf/)

### [MHCPreFwdOp](../operators/MHCPreFwdOp/) · duanyingjun

发射地板（空 kernel ≈7 µs）与 roofline 上限（0.27–0.95%）共同决定 90% 不可达；设备时延已贴近地板，按豁免路径提交。

[报告](../operators/MHCPreFwdOp/验收报告.md) · [性能记录](../operators/MHCPreFwdOp/perf/)

### [MLAVarlenFwdOp](../operators/MLAVarlenFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/MLAVarlenFwdOp/验收报告.md) · [性能记录](../operators/MLAVarlenFwdOp/perf/)

### [MoEExpertMLPFwdOp](../operators/MoEExpertMLPFwdOp/) · guoyihua

访存/权重流受限型；v3 净冷 MBU 92.47%（3 组会话）≥ 90%，按 MBU 判据豁免达标

[报告](../operators/MoEExpertMLPFwdOp/验收报告.md) · [性能记录](../operators/MoEExpertMLPFwdOp/perf/)

### [MoEPermuteAlignFwdOp](../operators/MoEPermuteAlignFwdOp/) · lvpanhao

② 算法/时延：纯索引数组无 FLOPs，2–3 次 launch 地板支配；perf6 把 t4096 −5~−9%、t512 −3~−9%，t1/t32 在交错 A/B 下 |Δ|≤1.3%。 见验收报告 §3。

[报告](../operators/MoEPermuteAlignFwdOp/验收报告.md) · [性能记录](../operators/MoEPermuteAlignFwdOp/perf/)

### [MoEPostPermuteFwdOp](../operators/MoEPostPermuteFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/MoEPostPermuteFwdOp/验收报告.md) · [性能记录](../operators/MoEPostPermuteFwdOp/perf/)

### [MoEPrePermuteFwdOp](../operators/MoEPrePermuteFwdOp/) · duanyingjun

MFU 无定义（flops=0），判据为 MBU/时延；设备 MBU 88–92%，对外时延受发射地板限制，按豁免路径提交。

[报告](../operators/MoEPrePermuteFwdOp/验收报告.md) · [性能记录](../operators/MoEPrePermuteFwdOp/perf/)

### [NSATopKVarlenFwdOp](../operators/NSATopKVarlenFwdOp/) · duanyingjun

roofline 随用例 16.6%–100%；long-context 7.31%（22.1 TFLOP/s）距 90% 11.6×，属实现差距；库内无同口径 GPU 基线，按豁免路径提交并标注待补。

[报告](../operators/NSATopKVarlenFwdOp/验收报告.md) · [性能记录](../operators/NSATopKVarlenFwdOp/perf/)

### [PagedKVCacheGatherFwdOp](../operators/PagedKVCacheGatherFwdOp/) · guoyihua

访存受限型；v3 净冷 MBU 92.26%（3 组会话）≥ 90%，按 MBU 判据豁免达标

[报告](../operators/PagedKVCacheGatherFwdOp/验收报告.md) · [性能记录](../operators/PagedKVCacheGatherFwdOp/perf/)

### [PagedKVCacheWriteFwdOp](../operators/PagedKVCacheWriteFwdOp/) · lvpanhao

② 访存/契约：prefill MBU 130%（实测 1:1 混合带宽 ~2.0–2.15 TB/s，超名义 1.6）；decode 2.1–2.5 µs 是 launch 地板；fp8 14.5 µs 受精确 clamp 2.56 µs（torch 语义契约）限制。 见验收报告 §3。

[报告](../operators/PagedKVCacheWriteFwdOp/验收报告.md) · [性能记录](../operators/PagedKVCacheWriteFwdOp/perf/)

### [RoPEFwdOp](../operators/RoPEFwdOp/) · lvpanhao

② 算法/形态：4 个 case MBU 90.6–92.6% 已达标；phi 88.2% 差 0.13 µs 到 90%（gather 0.57 + rotate 曝光 0.33）；decode 14–18% 受 launch 地板；perf10 5 候选+4 方向未过噪声门槛（plateau）。 见验收报告 §3。

[报告](../operators/RoPEFwdOp/验收报告.md) · [性能记录](../operators/RoPEFwdOp/perf/)

### [SamplingFromProbsFwdOp](../operators/SamplingFromProbsFwdOp/) · duanyingjun

MFU 由 AI 0.25 决定（上限 0.13%）；MBU 65.5%/83.9%（events/cont）。12-14：parts 双累加链+64 KB DMA+3 级流水、select lazy、host 快速派发；同进程 A/B 相对 12-11 版 cont 几何平均 1.28×，累计相对库内移植版约 1.83×，7/7 输出逐 bit 相同，按豁免路径提交。

[报告](../operators/SamplingFromProbsFwdOp/验收报告.md) · [性能记录](../operators/SamplingFromProbsFwdOp/perf/)

### [SSDChunkCouplingFwdOp](../operators/SSDChunkCouplingFwdOp/) · lvpanhao

② 带宽限制：3 次中位 grouped MBU 134.1%（35.2 µs、2.145 TB/s，报告注记混合峰值 2.0–2.15 TB/s）；2p7b 71.5%（同窗口受控 A/B −4.24%，生产方差大）；780m 51.0%（perf10 组合双缓冲）；perf13 grouped 再 −8.87%（persistent SimdVF+zh16）；GPU 对照待补。 见验收报告 §3。

[报告](../operators/SSDChunkCouplingFwdOp/验收报告.md) · [性能记录](../operators/SSDChunkCouplingFwdOp/perf/)

### [SSDChunkScanFwdOp](../operators/SSDChunkScanFwdOp/) · duanyingjun

roofline 上限 32.6% < 80% 达标线；相对库内实现 A/B 8.02×（≥1.0×），按豁免路径提交。

[报告](../operators/SSDChunkScanFwdOp/验收报告.md) · [性能记录](../operators/SSDChunkScanFwdOp/perf/)

### [SSDRecurrentFwdOp](../operators/SSDRecurrentFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/SSDRecurrentFwdOp/验收报告.md) · [性能记录](../operators/SSDRecurrentFwdOp/perf/)

### [TopKMaskFwdOp](../operators/TopKMaskFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/TopKMaskFwdOp/验收报告.md) · [性能记录](../operators/TopKMaskFwdOp/perf/)

### [TopKTopPMaskFwdOp](../operators/TopKTopPMaskFwdOp/) · lihang

MFU 低于 90%：结构上限已见 DESIGN_LIMIT，走豁免（评估分析见验收报告 §3）

[报告](../operators/TopKTopPMaskFwdOp/验收报告.md) · [性能记录](../operators/TopKTopPMaskFwdOp/perf/)

<!-- NONCOMPLIANT_END -->

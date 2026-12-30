# 算子问题与共用优化建议

当前反馈 **17** 条 · 共性评估 **0** 组 · 在审 **12** 项 · 历史线索 **15** 条

[进度](README.md) · [提交示例](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/examples.md#问题反馈) · [评估规则](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/review.md) · [扫描记录](https://github.com/Teeeio/advanced_compiler_agent/actions/workflows/operator-problems.yml)

## 建议联合评估

同一路线至少两个不同算子报告同一主题已复现。先确认根因，未知原因、待验证与旧记录不计。

当前没有达到条件的组合。

公共改动单独评审。保留原路径做同卡开关对照，核对所有受影响算子的正确性、逐例耗时与全量均值，出现回退先停用。

## 共享编译器补丁线索

**6 个算子附相同的编译器说明**　[DeltaNetRecurrentFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/DeltaNetRecurrentFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[GQABwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/GQABwdOp/submission/candidate/OPENTILE_COMPILER.md)、[GemmFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/GemmFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[MoEPostPermuteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/MoEPostPermuteFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[PagedKVCacheWriteFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/PagedKVCacheWriteFwdOp/submission/candidate/OPENTILE_COMPILER.md)、[TopKMaskFwdOp](https://github.com/Teeeio/advanced_compiler_agent/blob/team/operators/TopKMaskFwdOp/submission/candidate/OPENTILE_COMPILER.md)

说明文件相同不代表每个算子都依赖该补丁。先复核生成指令并隔离补丁收益，再评估是否统一纳入工具链。

## 历史 PR 中相似的现象

- OpenTileIR · 启动开销　[#135](https://github.com/Teeeio/advanced_compiler_agent/pull/135)、[#151](https://github.com/Teeeio/advanced_compiler_agent/pull/151)。算子 · 同卡测空内核和最小搬运，核对小用例预算。仅为线索，须核对是否同因。
- OpenTileIR · 归约　[#138](https://github.com/Teeeio/advanced_compiler_agent/pull/138)、[#144](https://github.com/Teeeio/advanced_compiler_agent/pull/144)。共用原语 · 对比分块归约、尾块处理和同步代价。仅为线索，须核对是否同因。

## 等待审核

[#190](https://github.com/Teeeio/advanced_compiler_agent/pull/190)、[#189](https://github.com/Teeeio/advanced_compiler_agent/pull/189)、[#188](https://github.com/Teeeio/advanced_compiler_agent/pull/188)、[#187](https://github.com/Teeeio/advanced_compiler_agent/pull/187)、[#185](https://github.com/Teeeio/advanced_compiler_agent/pull/185)、[#184](https://github.com/Teeeio/advanced_compiler_agent/pull/184)、[#183](https://github.com/Teeeio/advanced_compiler_agent/pull/183)、[#182](https://github.com/Teeeio/advanced_compiler_agent/pull/182)、[#177](https://github.com/Teeeio/advanced_compiler_agent/pull/177)、[#176](https://github.com/Teeeio/advanced_compiler_agent/pull/176)、[#157](https://github.com/Teeeio/advanced_compiler_agent/pull/157)、[#154](https://github.com/Teeeio/advanced_compiler_agent/pull/154)

## 当前反馈

同一算子同一路线只取最后合入的列表。已复现指提交者记录的现象，未做独立复验。

**分桶统计 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `gpt2-b17-mixed-float16`

- 现象　`混合 k 用例完整耗时 24.622 微秒，MBU 8.675%`
- 已试　`旧版同轮诊断关闭概率搜索后从 24.253 降至 11.346 微秒，短列表方案不适合全部行`
- 下一步　`试验按行的 k 和候选规模分组，先核算分组成本`

**并行调度 · 已复现**　DeltaNetFwdOp · AscendNPU-IR · [#174](https://github.com/Teeeio/advanced_compiler_agent/pull/174) · `prefill-16k-bfloat16`

- 现象　`分块准备与状态扫描分别耗时 160.707 和 197.853 微秒`
- 已试　`拆分求解后总耗时 371.263 微秒。完整融合去掉三份中间矩阵读写，但每路递推从 256 步增至 512 步，总耗时 1488.232 微秒`
- 下一步　`保留 W 和 U 的并行求解，单独对照扫描内重建注意力矩阵的收益`

**并行调度 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `train-16k-bfloat16`

- 现象　`跨块递推依赖仍在，仅扩展反向递推并行度会增加其他阶段耗时`
- 已试　`将矩阵乘前移后递推从 162 降到 72 微秒，门控却从 55 升到 291 微秒，已回退`
- 下一步　`先减少门控与梯度之间的重复读写，同时核对三段总耗时`

**整块搬运 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `llama-8b-b1-bfloat16`

- 现象　`单行 BF16 完整耗时 6.517 微秒，单例 MBU 90% 对应 0.356 微秒`
- 已试　`去掉全部选择计算，56 路纯读写仍需 2.237 微秒，折算 MBU 14.334%`
- 下一步　`复核小搬运并行布局、地址步长及生成指令`

**正确性 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `train-16k-bfloat16`

- 现象　`两个未采用的梯度重排候选最大误差分别为 0.01735 和 0.02645，均超出原生容差`
- 已试　`对照实现通过四输出检查，保留原记录中单处门控改用 BF16 后的异常线索`
- 下一步　`固定输入逐个还原矩阵乘次序和精度转换，核对四路梯度并提取最小复现`

**流水同步 · 已复现**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `llama-8b-b1-float32`

- 现象　`两段拷贝间增加一次跨核同步后，耗时从 3.025 增至 3.181 微秒`
- 已试　`固定 16 路布局对照，每组 15 个窗口，差额含流水停顿与抖动`
- 下一步　`评估短列表选择与跨核归并能否减少等待`

**环境 · 已复现**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `算子级`

- 现象　`同进程多个实现共用内核名称时出现运行时错误 507015，首次批次未计分`
- 已试　`更换进程并分配独立符号后启动成功，尚未确认根因`
- 下一步　`用独立最小样例核对混合核与向量核同名时的派发元数据`

**验收口径 · 待验证**　DeltaNetFwdOp · AscendNPU-IR · [#174](https://github.com/Teeeio/advanced_compiler_agent/pull/174) · `算子级`

- 现象　`FLA 参考的 64 阶合并路径曾报 UB 未对齐，正式参考配置待确认`
- 已试　`隔离环境仅给预填充指定 16 行分块，12 例主输出与末状态通过开发校验，另有 CPU 递推交叉检查`
- 下一步　`请维护者确认参考配置及精度阈值，再按团队口径独立复验`

**验收口径 · 待验证**　TopKTopPMaskFwdOp · AscendNPU-IR · [#153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) · `算子级`

- 现象　`8 例纯读写等权平均 71.24%，5 个大批量用例均超过 90%`
- 已试　`核对字节哈希与设备计时，只能说明当前布局的表现`
- 下一步　`请联合复测纯读写，确认小批量能否按时延或相对加速比评价，确认前沿用 MBU 90%`

**验收口径 · 待验证**　DSAPagedFwdOp · OpenTileIR · [#167](https://github.com/Teeeio/advanced_compiler_agent/pull/167) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 3 例并补齐 results.jsonl`

**验收口径 · 待验证**　DeltaNetChunkBwdOp · OpenTileIR · [#166](https://github.com/Teeeio/advanced_compiler_agent/pull/166) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 9 例并补齐 results.jsonl`

**验收口径 · 待验证**　GLAChunkBwdOp · OpenTileIR · [#186](https://github.com/Teeeio/advanced_compiler_agent/pull/186) · `算子级`

- 现象　`本轮开发输入由同版 Torch 前向生成，缺少正式 GPU 同输入和独占锁频证据`
- 已试　`已通过原生用例审计及四输出开发校验`
- 下一步　`取得 GPU 输入和独占条件后执行全量 pytest 与三轮逐例复验`

**验收口径 · 待验证**　GLARecurrentFwdOp · OpenTileIR · [#168](https://github.com/Teeeio/advanced_compiler_agent/pull/168) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 8 例并补齐 results.jsonl`

**验收口径 · 待验证**　MHADecodePagedWithKVCacheFwdOp · OpenTileIR · [#169](https://github.com/Teeeio/advanced_compiler_agent/pull/169) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 7 例并补齐 results.jsonl`

**验收口径 · 待验证**　MHCPostFwdOp · OpenTileIR · [#170](https://github.com/Teeeio/advanced_compiler_agent/pull/170) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 3 例并补齐 results.jsonl`

**验收口径 · 待验证**　SSDStatePassingFwdOp · OpenTileIR · [#171](https://github.com/Teeeio/advanced_compiler_agent/pull/171) · `算子级`

- 现象　`本地 OpenTileIR Stage 4 开发记录尚未按新仓官方 runner 重采 3/15/1GiB 样本`
- 已试　`已提交 OpenTileIR 候选与本地开发证据说明，未沿用旧 AscendNPU-IR 数据`
- 下一步　`在合规 950PR 用官方 runner 复验 6 例并补齐 results.jsonl`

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

**向量转换 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#151](https://github.com/Teeeio/advanced_compiler_agent/pull/151) · `qwen3-235b-fp8-bfloat16-float8_e4m3fn`

- 现象　`该例向量耗时占比约60%至75%，平均耗时11.77微秒。`
- 已试　`按64个元素分块时，转换指令不支持64路FP32向量。`
- 下一步　`评估FP8饱和转换支持，核对溢出和非数值处理后复测两例。`

**启动开销 · 已复现**　MHCPostFwdOp · AscendNPU-IR · [#99](https://github.com/Teeeio/advanced_compiler_agent/pull/99) · `算子级`

- 现象　`3例耗时集中在1.48至1.78微秒，平均MBU仅3.55%。`
- 已试　`已用单个内核完成混合计算，3例最大绝对误差均为0。`
- 下一步　`锁频复测3例，另评估能否与上下游融合以减少启动次数。`

**启动开销 · 已复现**　MoEPostPermuteFwdOp · OpenTileIR · [#135](https://github.com/Teeeio/advanced_compiler_agent/pull/135) · `算子级`

- 现象　`9例中5例声明读写量仅25至37千字节，耗时约2微秒。`
- 已试　`按隐藏维分块并展开加权累加，9例正确，平均MBU为18.19%。`
- 下一步　`分开测小用例固定开销和大用例带宽，再评估整体提升空间。`

**启动开销 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#151](https://github.com/Teeeio/advanced_compiler_agent/pull/151) · `odd-tokens-and-page-float16-float16`

- 现象　`声明读写量仅7224字节，耗时1.51微秒，MBU为0.30%。`
- 已试　`空核实测约0.42微秒，每增加一块约增加0.015微秒。`
- 下一步　`同卡复测空核和小用例，区分启动与实际搬运的耗时。`

**归约 · 已复现**　AmaxFwdOp · OpenTileIR · [#138](https://github.com/Teeeio/advanced_compiler_agent/pull/138) · `算子级`

- 现象　`连续输出平均MBU为77.86%，两个4 MiB短例仍有明显差距。`
- 已试　`去掉归约和写回后，两例纯搬运仍需3.916和3.878微秒。`
- 下一步　`新读法先测两例冷读，为归约和写回留出时间后再做全量对照。`

**归约 · 已复现**　FP8QuantPerTokenGroupFwdOp · OpenTileIR · [#144](https://github.com/Teeeio/advanced_compiler_agent/pull/144) · `算子级`

- 现象　`5例完整量化平均MBU为28.78%，减半分块后首例变慢7.15%。`
- 已试　`移除求峰值和动态归一化，极简核逐例选优折算仅32.54%，不计分。`
- 下一步　`先用3072行的两种精度对照新读写路径，再恢复完整归约。`

**流水同步 · 已复现**　PagedKVCacheWriteFwdOp · OpenTileIR · [#151](https://github.com/Teeeio/advanced_compiler_agent/pull/151) · `算子级`

- 现象　`每块8行时，多缓冲版本出现全流水屏障，耗时从28增至662微秒。`
- 已试　`改用两个半块交叠读写，7例正确，平均MBU为46.97%。`
- 下一步　`用同一分块复查屏障插入条件，核对缓冲区间的真实依赖。`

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

**验收口径 · 待验证**　RoPEFwdOp · AscendNPU-IR · [#146](https://github.com/Teeeio/advanced_compiler_agent/pull/146) · `interleaved-1d-2k-float16`

- 现象　`该例MBU为12.01%，7个用例中有5个小用例。`
- 已试　`改为56块并调整缓存提示，同等字节量的纯拷贝仍需2.459微秒。`
- 下一步　`请维护者核对7例的声明读写量和目标口径，保留原计分。`

**验收口径 · 待验证**　AmaxFwdOp · OpenTileIR · [#138](https://github.com/Teeeio/advanced_compiler_agent/pull/138) · `算子级`

- 现象　`放宽两个短例的输出布局后，5例平均MBU为78.95%。`
- 已试　`单独对照了直接连续写回和额外连续化，仍保留连续版计分。`
- 下一步　`请确认是否允许非连续输出，以及何时必须计入连续化开销。`

# Ascend 910B2C 双种子复验

[RMSNorm 经验发布与迁移实测](rms-experience/README.md)覆盖 4 个来源用例和 2 个留出用例。系统按精度发布 2 组策略，第二批任务检索命中后才获准执行。6 例均来自原清单，单列证据，保留下方历史批次统计。

[持续反馈 D/B/A 实测](agent-db/README.md)分别统计 D 相对 B、A 的两轮直接对照和保护后的结果。

[经验库 B/C 实测](agent-bc/README.md)包含修复后的 TopP 反例、六算子 18 例同卡对照和异选实现的反序复测。

[六算子 A/C 独立实测](agent-ac/README.md)包含提名、选型、回退和第四组输入的复测数据。该实验单独统计，保留下方历史清单的分母。

## 截至 PR #29 的最近结果

按算子和用例取最后一次复验，75 个算子的 790 个不同用例均通过本批参考对照和设备计时。313 例保留候选，477 例保留基线。纯 TileLang 试验只覆盖 7 个算子。比较基线随批次改变，不能把加速比相乘或据此判断 950PR 达标。

| 最近一次使用的实现 | 通过复验 | 保留候选 | 保留基线 |
|---|---:|---:|---:|
| 纯 TileLang | 50 | 33 | 17 |
| TileLang 与框架混合 | 55 | 17 | 38 |
| PyTorch 框架对照 | 685 | 263 | 422 |
| 合计 | 790 | 313 | 477 |

[#29 同源码复测](repeat-audit/comparison.md)覆盖 14 个算子的全部 105 个纯 TileLang 和混合用例。种子 75 初筛、193 复验的计时和容差不变。计时结束后用种子 389 重新造数，基线和候选都通过原输出检查和输入完整性检查。**46 例两次保留同一候选，54 例两次保留基线，5 例选型改变。** 纯 TileLang 中有 30 例连续保留同一候选，建议优先在 950PR 上复验。

| 选型改变的用例 | 上次候选更快 | 本次候选更快 | 本次选择 |
|---|---:|---:|---|
| Add · linear-bias-fp16 | 5/6 | 6/6 | 候选 |
| Add · linear-bias-fp32 | 5/6 | 6/6 | 候选 |
| Amax · mlp-intermediate-float32 | 5/6 | 6/6 | 候选 |
| FusedTopK · ds-v3-grouped-t64-bfloat16 | 4/6 | 6/6 | 候选 |
| SSDStatePassing · 1p3b-fp16 | 6/6 | 2/6 | 基线 |

这 5 例均保留[逐对样本](repeat-audit/cases.csv)和[两轮对照](repeat-audit/comparison.csv)。例如 SSDStatePassing 上次的基线与候选中位数为 99.215 和 98.486 µs，本次为 100.591 和 100.811 µs。单轮略快不能证明收益可重复。新一轮只添加实测证据，未新增或撤销策略。

各批次共 1,022 条研究回执，含 992 次通过和 30 次历史失败。通过的任务中，133 次安排独立 Profiler 采集，129 次取得记录，覆盖 73 个算子。[#16 的 4 个 MoE 用例](transfer/summary.md)未取得任务明细。MLAVarlenBwdOp 和 IndexedExpertMLPFwdOp 尚无独立 Profiler 记录。所有选型均使用 NPU Event 耗时。

[804 行对照表](cases.csv) 将历史 950PR 主计时、MFU 与 MBU、MFU 差距、最近一次 910 复验和单次参考对照并列。按历史 MFU 严格大于目标统计，19 例过线、653 例未过线、132 例缺值。后者包括 108 例缺主计时、15 例按延迟判定、7 例 FLOPs 为零、2 例未报 MFU。Engram 的 24 条原记录中有 14 条重复出现在其他算子的报告内。逐条核实了计时、原始 ID 和参数，保留历史行并列出[实际归属](../../../scripts/verification/ledger/data/aliases.json)，不重复计算 910 结果。

| 批次 | 实测证据 | 结果 |
|---|---|---|
| #10 | [44 项复验](sweep/summary.md) · [样本](sweep/cases.csv) | 9 个 TopP 在两个种子上逐位一致。新增 SSDChunkCumsum、Hadamard、MergeAttentionStates、TopK。 |
| #11 | [60 项复验](native/summary.md) · [样本](native/cases.csv) | Amax 的 5 例纯 TileLang 中 1 例保留新分块。TopP 的 9 例均采用混合实现。新增 6 个算子的框架对照。 |
| #12 | [22 项复验](hybrid/summary.md) · [样本](hybrid/cases.csv) | RMSNorm 5 例中 2 例保留新分块，MinP 8 例均保留原方案。新增 SSDStatePassing 和 SSDChunkCoupling。 |
| #14 | [80 项复验](portability/summary.md) · [样本](portability/cases.csv) | 74 例完成，27 例保留候选。纯 TileLang 的 RMSNorm 有 15/16 例保留新分块，MHCPost 两例保留基线。KV 和 MoE 增加 56 个用例。 |
| #15 | [140 项复验](attention/summary.md) · [样本](attention/cases.csv) | 140 例通过，35 例保留候选。补测 SSD、卷积、注意力和状态递推。 |
| #16 | [130 项复验](transfer/summary.md) · [样本](transfer/cases.csv) | 130 例通过，46 例保留候选。5 例纯 TileLang，125 例框架对照。 |
| #17 | [64 项复验](cross-checks/summary.md) · [样本](cross-checks/cases.csv) | 64 例通过，42 例保留候选。覆盖反向、稀疏注意力和状态扫描。 |
| #18 | [14 项复验](extended-study/summary.md) · [样本](extended-study/cases.csv) | 14 例通过，11 例保留候选。含链式采样、变长 MLA 和 Lightning Indexer 的 3 个 BF16 输入。 |
| #19 | [73 项复验](long-attention/summary.md) · [样本](long-attention/cases.csv) | 73 例通过，28 例保留候选。长序列 GQA、MLA、GDN 和 DeltaNet 分块前向。后者按原验证器核对主输出，另检中间状态，不将其标为原验证器全覆盖。 |
| #20 | [56 项复验](large-workloads/summary.md) · [样本](large-workloads/cases.csv) | 56 例通过，16 例保留候选，均来自 KDA。DSA 以完整稠密计算为参考，覆盖到 128K。 |
| #21 | [14 项复验](packed-gradients/summary.md) · [样本](packed-gradients/cases.csv) | 全部通过并保留基线。含 4 项变长 MLA 反向，按请求核对 dQ、dK、dV。 |
| #22 | [39 项复验](expert-weights/summary.md) · [样本](expert-weights/cases.csv) | 36 例通过并保留基线，含 7 项 Kimi K2 共享专家。另 3 项在主机内存预检中止，无计时。 |
| #23 | [66 项复验](packed-storage/summary.md) · [样本](packed-storage/cases.csv) | 全部通过，24 例保留候选。包含 15 项 Lightning Indexer、14 项 FP8 存储分组矩阵乘和 7 项按概率采样。 |
| #24 | [2 项复验](double-fft/summary.md) · [样本](double-fft/cases.csv) | 两种 complex128 规格都通过并保留基线。 |
| #26 | [30 项复验](oracle-replay/summary.md) · [样本](oracle-replay/cases.csv) | 12 项 GLA、18 项 DeltaNet 全部通过输出和末态对照，6 例保留候选。详情见下文的独立诊断。 |
| #27 | [3 项补测](expert-recheck/summary.md) · [样本](expert-recheck/cases.csv) | #22 的 3 项 DS-v3 专家上投影按原内存门槛、规模和协议补测，全部通过并保留基线。 |
| #29 | [105 项复测](repeat-audit/summary.md) · [样本](repeat-audit/cases.csv) | 105 项通过，50 项保留候选。15 项独立性能采集完整。 |

**SSDStatePassing** 的纯 TileLang 实现有 6 例在初筛失败。用有初态的 `1p3b-init-fp16` 复现，前两步均在容差内，第三步的最大绝对误差为 0.2803。从输出反推，衰减系数重复使用首项 0.97364，原第二项约为 0.77216。保留 #14 原样，#15 改用一维 UB 索引和线性地址，沿用原输入与容差，6 例全部通过，其中 3 例保留候选。

**长序列和大权重** 在 #20 的 `kda-tp8-65536-bfloat16` 上，基线和候选的耗时中位数分别为 97.88 和 50.25 毫秒。DSA 在 96K 和 128K 上延后归一化均较慢。#22 中 3 项上投影在分配权重前触发 48 GiB 可用内存门槛。当时容器的文件缓存约占 15 GiB，未触发 OOM。只释放本项目已归档的输入和闲置参考库的文件缓存，保留检查门槛、原始权重规模及计时协议。

**低精度存储与采样** 在 #23 中，E4M3FN 输入按原始字节校验，设备解码和转换计入耗时。分组矩阵乘使用 FP32 运算，未验证原生 FP8 指令性能。台账 `FP8QuantPerTokenGroupFwdOp` 的五项规格与昇腾交付的 `FP8QuantFwdOp` 对齐，使用四维输入、1e-4 下限和缩放因子、编码两个输出。通用 GPU 清单的展开输入和 1e-10 下限不用于这批复验。按概率采样的七个短名称根据批量、词表大小、运算量和字节量关联，重建的是规格，历史随机输入和旧计时未还原。

**TopP** 的 CPU 参考与逐位比较保持不变。#10 在 NPU 上对齐单精度指数和分道累加，代价是大量串行操作。#11 只将 16 路累加移至 TileLang。相对同批逐步累加的框架实现，9 例加速比的中位数为 16.10 倍。单行 FP32 的任务数从 8121 降到 107。只有 FP16、BF16 满足跨用例策略准入，FP32 仍为单例证据。

**Add** 的 6 次等形复验由已发布的 4096 分块策略触发。3 个 FFN 用例采用 8192，耗时下降约 11%。3 个预填充用例保留 4096。不把本次对比归因为知识库的独立收益。

**RMSNorm 和 MinP** 的混合实现都包含框架开销。RMSNorm 在 70B 的 FP16 和 BF16 预填充上，512 列相对 256 列分别缩短 8.47% 和 8.53%。本批没有直接对比原生融合。MinP 的 8 个候选全部更慢，建议下次检查归约、合并和写掩码能否一起完成。

**检索** 逐例核对了 790 个用例在两种设备下的检索结果。910B2C 有 995 条实测记录（含 3 条早期试点和 992 条研究回执）和 21 个策略索引。按证据集合去重得到 7 组策略，涉及 Add、RMSNorm 和 TopP。950PR 对这批证据的命中为 0。历史策略只给出优先复测建议。

**Add 的留出对照** 使用 [预先确定的方案](../../../scripts/verification/study/guide_ab.py) 和两个未参与前述选型的形状。两组都尝试三个宽度，前两个均为 2048、4096，第三个分别为 1024 和按同设备策略推导的 8192。两组分别选出 4096 和 8192，再用第三个随机输入交错计时。[六组原始结果](add-holdout.json)中，五组的六对样本都支持 8192，中位耗时下降 2.87%–3.86%。768×11008 的 FP32 有快有慢，不能判定。结果限于本设备、本搜索空间和本次预算，未据此发布新策略。

## 双精度 FFT 和 FLA 独立诊断

- [双精度 FFT](diagnostics-fft.csv) 的 4K 和 1M 两个规格各测两种实现、两个种子。8 次均与 CPU 的双精度结果一致。
- [FLA 首轮](diagnostics-fla.csv) 使用同一张 910B2C 和独立的 PyTorch 2.7.1、FLA 0.5.2 环境。GLA 24 次均匹配 CPU 递推，DeltaNet 20 次匹配。其余 16 次均在无初态预填充的编译阶段报 `MLIRCompilationError`，未产生可比较的输出。
- [DeltaNet 补测](diagnostics-fla-zero.csv) 仅在调用 FLA 时将缺省初态显式表示为 FP32 零矩阵。8 个规格、两个种子的输出和末态均匹配 CPU。原空初态编译故障仍可查，台账将补测标为「FLA 零初态」。后续主环境复验从已校验的张量读取输入和参考值，候选仍接收原始空初态。两份回执的匹配项合计覆盖 60 组不同输入。

见[运行环境与复现步骤](../../../scripts/verification/study/README.md)。独立诊断只核对数值。双种子复验另行比较两种框架实现的耗时。

## 单次参考对照

[首轮](reference.csv)在 910B2C 与 CPU 上执行清单参考函数，未调用 950PR 交付内核。共 58 个算子、653 个工作负载，445 例匹配、103 例执行异常、84 例跳过、9 例输出未完全检查、6 例不匹配、6 例超时。578 例能定位到历史用例，其余保留完整清单 ID。首轮在构造工作负载后固定种子，部分构造过程有随机性。输出位于 NPU 不能单独排除内部回退。这里的秒数包含造数和参考计算，不能用来计算吞吐、MFU 或 MBU。

- [NSA 补测](nsa-recheck.csv)在目标设备构造工作负载内部保存的门控张量，4 例匹配。保留首轮错误。
- [大规格补测](extended.csv)按原计划和输入尺寸延长超时，并分开运行大内存用例。原先的 6 个超时和 14 个内存跳过项全部匹配，包括 DSA 128K、3 个变长 MLA 反向和 11 个 MoE 用例。叠加两批补测，653 例中 469 例匹配，能明确挂到历史行的匹配项有 414 个。
- [RoPE 定位](rope.jsonl)在构造前固定种子。7 例中 3 例复现超差。用 CPU 三角表在设备上旋转均通过，设备三角表配 CPU 旋转则重现差异。这解释了本次 3 例，无法还原首轮第 4 个随机样本。
- [采样补测](sampling.csv)对两类算子的 14 个工作负载分别运行原始 65,536 次抽样检验，均通过。这里验证的是参考程序的概率分布。

首轮扫描使用 `528ed2a` 版 [计划生成器](../../../scripts/verification/study/reference_plan.py) 和 `e6405dd` 版用例表。执行计划的 SHA-256 为 `e72aeed0b2a16ba698f5ff369cc24e6db1479ca5671d5ba618922eeb14081503`。按原版生成计划后，用 [reference_report.py](../../../scripts/verification/study/reference_report.py) 依次传入计划、首轮、NSA 和大规格 CSV，可重建台账索引。原始回执保持原标签。Engram 的 3 条反向结果按基准文件里的实际算子映射至带 `#2` 的用例。

## 75 个交付包的准备情况

- [本地 CPU 参考](cpu-reference.csv) 运行 62 项，[大内存补测](cpu-large.csv) 覆盖其余 11 个原先因内存跳过的用例。合计 73 个算子各取一个原始工作负载，68 项来自昇腾清单，5 项来自通用清单。这里只验证参考能生成输出。DeltaNetFwdOp、GLAFwdOp 依赖 FLA，另按上文做了 CPU 递推与设备输出的交叉检查。
- Hadamard 只取 `base_order=1` 的蝶形分支，隔离未使用的算子导入。FusedMoESharedExpert 的最小用例没有共享权重，按[原参考](../../../TileOPs-ascend950/workloads/moe.py#L978)只返回路由结果，不能证明共享专家路径正确。
- [SDK 差异](sdk.csv) 用方舟实机的公开符号表对照交付源码。74 个包引用该镜像缺少的 `tilelang.ascend.language`。其余 1 包为间接引用，无法凭静态扫描判定能否运行。
- [108 条主计时空值](history-audit.md) 均已逐条核对。缺少可对齐的证据，未回填。后续处理见[迁移清单](migration.md)。

### 复现 CPU 检查

在受信任的仓库副本用 Python 3.12、PyTorch、PyYAML 和 einops 0.8.2 运行 `python scripts/verification/study/reference_smoke.py`。Linux 大内存主机用同一脚本追加 `--large`，按第一次输出的跳过项逐进程执行，核对用例和全部输入规格。首批用 PyTorch 2.6.0 单线程，方舟补测用 2.10.0、8 线程、64 GiB 主机内存。补测 CSV 中的秒数含进程启动、造数和参考计算，峰值是进程最大常驻内存，均非设备计时。

方舟为 Python 3.11.15。通用清单的两个 MLA 反向用例首次因 Python 3.12 的泛型语法无法加载。仅在临时副本中移除 [forward_arguments](../../../TileOPs/src/tileops/manifest/_signature.py#L233) 函数名后的 `[T]`，保留延迟求值的类型注解和原始计算。补测文件依次汇合首次完成的 3 项、昇腾清单剩余 6 项及通用清单 2 项。原始交付和清单未改动。

## 首轮及第一次补测的历史结果

[首轮 68 例](first/summary.md) · [首轮样本](first/cases.csv) · [补测 12 例](recheck/summary.md) · [补测样本](recheck/cases.csv) · [75 个交付包迁移清单](migration.md)

在模力方舟单张 910B2C 上，5 个算子的 68 个不同用例有 59 个通过正确性和计时检查。43 个保留新候选，16 个保留基线，9 个 TopP 的掩码仍与 CPU 不一致。每个用例只计最近一次已完成的双种子复验。[首轮 PR #7](https://github.com/Teeeio/advanced_compiler_agent/pull/7) 的失败记录仍可查，[PR #8](https://github.com/Teeeio/advanced_compiler_agent/pull/8) 仅补测这 12 个用例。

| 实现及范围 | 用例 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|
| Add · TileLang 分块 | 9 | 7 | 2 | 0 |
| Add · PyTorch 通道广播 | 3 | 1 | 2 | 0 |
| RMSNorm · 原生融合与分步计算 | 34 | 34 | 0 | 0 |
| Amax · 框架归约 | 5 | 0 | 5 | 0 |
| MinP · 掩码写入 | 8 | 1 | 7 | 0 |
| TopP · 全词表排序和掩码 | 9 | 0 | 0 | 9 |

本次用独立的 910B2C 试验实现比较候选。仅表中第一行执行 TileLang。其余 59 例是框架对照。原 950PR 交付内核、GPU 精度、正式 MFU、MBU 和验收结论均未更新。其余 70 个算子已盘点，未在本批运行。

75 个交付包均通过清单和目录结构检查。其中 [FusedMoESharedExpertFwdOp](../../../operators/FusedMoESharedExpertFwdOp/MANIFEST.yaml) 与 [KDAFwdOp](../../../operators/KDAFwdOp/MANIFEST.yaml) 记录的正确性用例数为 0。前者还同时标记通过，需补齐原始证据再判断。

## 哪些结果值得复测

- **等形 Add**。两个形状、三种精度均选 4096 元素分块。相对各自 2048 元素基线，复验加速 1.763–1.897 倍。广播偏置只有 BF16 通过持续加速条件。FP16 和 FP32 虽然候选中位数略低，仍保留基线。
- **BF16 Add**。首轮直接相加未通过编译。补测在 UB 中升至 FP32 相加，再舍入至 BF16，3 例均严格匹配 CPU。预填充从 165.907 降到 94.118 µs。两版都做同样的类型转换，此处收益比较的是分块大小，不能据此推断类型转换更快。
- **RMSNorm**。34 个用例中，原生融合相对分步实现的逐例加速比中位数为 4.623 倍。6 个超大形状两版都分 4 块，计入拼接。可用作后续 TileLang 性能对照。
- **Amax 与 MinP**。Amax 全部保留基线。MinP 仅 `llama-8b-b256-float16` 选择 `where`，413.241 降到 396.035 µs，不推广到其他形状。

## TopP 差异定位

[诊断脚本](../../../scripts/verification/study/diagnose_topp.py) · [两种子逐例掩码差异](recheck/topp-diagnostic.csv) · [仓库端点定义](../../../TileOPs-ascend950/src/tileops/ops/sampling/top_p_mask.py)

对每个输入逐步将计算移到 NPU，保持原 CPU 参考、输入和逐位检查。表中统计至少有一个掩码差异的输入组。诊断 CSV 从方舟终端的独立输出逐行转录，不参与计时、准入或复验结论。

| 移到 NPU 的计算 | 有差异 / 共 18 组 | 位置差异总数 |
|---|---:|---:|
| 只求阈值和写掩码，使用 CPU 概率、排序和前缀。分别试 amin 和 gather | 各 0 | 各 0 |
| 再加入 cumsum | 1 | 2 |
| 再加入排序 | 1 | 2 |
| 再加入 softmax，即首轮完整路径 | 12 | 363 |
| 完整路径单独处理 p=1 端点 | 12 | 361 |

主要差异在加入 NPU softmax 后出现。仍有 8 组在首行以外产生差异，仅改 p=1 不能解决。#7 和 #8 在计时前的种子 75 上均有 9 个失败，未发布 TopP 耗时或方法。后续修正见上方 #10、#11。不得将 CPU 预计算的子步骤当成 NPU 整算子的性能。

## 复核协议与首轮入库

设备为 Ascend 910B2C，x86_64，Python 3.11.15，torch 2.10.0+cpu，torch_npu 2.10.0，TileLang 0.1.4，CANN 9.0.0。按[试验协议](../../../scripts/verification/study/README.md)用种子 75 筛选，193 复验。预热 3 次，NPU Event 计时，ABBA 三轮。只有筛选中位数更低且复验 6 对耗时全低才保留候选。Profiler 另行采集。

控制端从两轮发布 59 条测量事实，含 16 条保留基线的记录。跨形状的 5 条方法按适用用例展开为 13 个索引，涵盖等形 Add 的 3 个精度和预填充 RMSNorm 的 2 个精度。用台账快照按 68 个用例分别查询两个设备，910B2C 能查到上述证据，950PR 查询均为空。检索命中不能证明新 Agent 已采纳方法。

在仓库根目录使用受控的原始回执和对应的台账快照重放。每个提交使用独立目录，不同领取批次的回执按同一提交的完整计划汇总后再重放。

```bash
python scripts/verification/study/report.py --raw "$RECEIPT" --snapshot "$SNAPSHOT" --output "$OUT"
python scripts/verification/study/inventory.py --check
```

公开 CSV 提供筛选样本、两版各六次复验样本及模块摘要。19 个批次中，5,988 个初筛样本和 11,904 个复验样本与台账逐值一致。1,022 条任务的模块摘要均匹配对应提交。自 #19 起，388 条任务另有执行器摘要，均与提交一致。此前 634 条缺少该字段，无法仅凭快照核实当时加载的执行器。#29 的设备回执另含实际执行器摘要与第三种子检查结果。失败变体的具体错误需看批次报告及原始回执。私有回执、台账快照和任务券留在受控环境。

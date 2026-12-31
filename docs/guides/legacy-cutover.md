# 全仓旧交付开发测试切换

审核使用每个算子在旧交付中实际执行的用例与计时定义。正式验收按独立的 TileOPs 规则执行。开发阶段仍按当前主指标和目标对完整用例等权计算。

## 原始资料核对

[75 项核对表](../../scripts/stages/legacy_cutover_audit.json)逐项记录固定提交、交付文件、旧用例、计时参数与缺项。旧测试入口、归档命令或与原始用例绑定的运行配置可作为口径依据。历史性能成绩另按现有证据规则确认。

| 核对结果 | 项数 | 含义 |
|---|---:|---|
| 已生效 | 2 | RoPE、SSDChunkCumsum 已用旧交付开发配置 |
| 原记录一致 | 2 | 两个 FusedMoE 的逐例证据与当前合入 R35 相同 |
| 已找到旧用例与主要计时 | 28 | 本次从 48 项中补回 5 项，候选配置已随本 PR 接入开发自检 |
| 有影响切换的缺项 | 43 | 详见每项 `blocker`。常见缺项为实际采集命令、预热或采样配置，以及原用例与报告的对应关系 |

DSADense 的旧报告引用独立 `bench_dsa.py`，并记录 17 例和 cont 三次中位数。公开旧交付未归档该脚本及连发批量、预热和缓存设置。SamplingFromProbs 的旧 7 例已对照，归档缺少当轮 bench5 的完整采集参数。不同轮次的计时设置分别保存。

## 本轮核实的配置

| 算子 | 旧用例 | 开发计时及来源 |
|---|---:|---|
| IndexedExpertMLPFwdOp | 8 | 预热 3，刷 1 GiB，15 次设备忙区间并集耗时取均值。[旧 PR #38](https://github.com/xiaolv-667/advanced_compiler_agent/pull/38) · [#41](https://github.com/xiaolv-667/advanced_compiler_agent/pull/41) |
| MLAVarlenFwdOp | 4 | 同上。[旧 PR #38](https://github.com/xiaolv-667/advanced_compiler_agent/pull/38) |
| MoEPostPermuteFwdOp | 7 | 同上。旧交付只跑了这 7 例，当前正式用例的 9 例独立保留。[旧 PR #41](https://github.com/xiaolv-667/advanced_compiler_agent/pull/41) |
| MLADecodeWithKVCacheFwdOp | 26 | 预热 3，刷 1 GiB，15 次内核时长求和后取均值，纳入指定 AICPU。[旧 PR #18](https://github.com/xiaolv-667/advanced_compiler_agent/pull/18) |
| SSDChunkScanFwdOp | 4 | 预热 3，刷 1 GiB，候选每例 15 次 FFTS 忙区间并集耗时取中位数，旧输入种子可追溯。[旧 PR #60](https://github.com/xiaolv-667/advanced_compiler_agent/pull/60) |

以上口径用于后续开发取证。IndexedExpertMLP、MLAVarlen、MoEPostPermute 与 MLADecode 的旧计时种子没有归档，后续实测使用仓库的确定性输入种子。旧样本能否作为某个实现的成绩，仍由逐例证据和实现版本关联来决定。

原 24 项中，CausalConv1d 的旧分支补找到了 Round 15 的五例和对应内核，平均 MBU 90.056%，当轮实际预热和交错分组仍缺。SharedExpert 的 R11 只重测一例，其余五例来自 R8，单条历史达标标记不能证明同一实现的六例都已测。RoPE 的原 PR 和备用提交分支都仍是 61.074% 对应的另一套用例。SSDChunkCumsum 的两套现存证据见原 PR #200，原达标轮的逐例计时仍缺。

## 切换前重放

以 `team` 的 `f87f808a7d92` 和报告的 `d8c9c2f5b16e` 为对照。72 个合入快照重新校验并渲染，19 个 S4 按各自提交记录复算。这 19 项中 2 项旧记录与当前一致，9 项已找到旧用例与主要计时，8 项仍有旧口径缺项。历史版本保留对应的用例、成绩及达标阶段。后续替换版本按目标用例独立核对，同一用例版本才检查性能回退。

| 原 PR | 当前自动审核结果 |
|---|---|
| #195 RoPE | 按已切换的旧 7 例补交候选实现和对应逐例记录 |
| #200 SSDChunkCumsum | 当前成绩使用 FFTS。按已切换的 Event 口径配套实测材料 |
| #203 SamplingFromProbs | 原 24 项需满足 S4，当前为 S3 |
| #157 ChainSpeculativeSampling | 问题反馈主题或状态待修正 |
| #204 MHCPre | 缺独立的「问题反馈」标题 |
| #1 MinP | 草稿示例 |

重放用固定 PR head 和真实提交文件，GitHub 状态、评论及合并请求在本地记录。组员可继续更新已有 PR。上线前用最终配置再重放同一批入口，并比较台账的用例数、阶段、均值和版本。

本 PR 支持按用例设置采样次数和按轮取中位数。5 项新候选配置只用于本 PR 的核验，最终在同一个维护 PR 激活全仓配置。

## 剩余缺项

| 算子 | 缺少的证据 |
|---|---|
| AddFwdOp | 原 PR #33 与 guoyihua 后续旧交付分支可复核 v3 12 例；原始 tasks/caliber-retest/summary_v3_AddFwdOp.json、采集脚本和 12-11 当轮启动参数未随公开交付。缺预热、每例原始采样数和逐单元/dtype 分母。opt_log 的 5 warm-up/15 次对应 11-25 旧 1.4 TB/s 冷测，不能记作本轮。 |
| CausalConv1dFwdOp | 已追到原交付后续分支 Round 15，缺 FINAL_CLOSEOUT_REPORT.md、对应采集程序及当轮每用例预热、60 轮的内外层组织与输入种子。12-11 v3 同名采集与 12-03 优化实验都不能填本轮缺项。 |
| CausalConv1dUpdateFwdOp | 原 PR #34 已补全选择范围、五次采样、read-flush 和实际逐例计量分母；wrapper 调用的 work/perf/k1.sh、bench_kernel_only.py 未在旧 head 或作者公开 TileLang 分支归档。该轮预热、read-flush 实际字节数及原始启动种子待核。 |
| ChainSpeculativeSamplingFwdOp | 归档报告明确 msprof 实测，但其 run.json 来源 c17ea4413213689a835ccc491328dbea5b0c691b 不在公开原仓可读取提交中。原 pytest 命令未记 msprof 实际 launch-count 与 warmup；需要原采集调用或启动 stdout。归档相近版本的 fixture 默认不能当成本轮证据。 |
| DSADenseFwdOp | dsa-opt-20261215/bench_dsa.py 不在 ef3b39fd、旧公开 #16 fed8bde5、#35 9563f130 源码树和本地索引，cont 批量大小、预热、刷缓存与未舍入 FLOP 待原入口 |
| DSAPagedFwdOp | 后续公开交付分支仅归档 v21 三例汇总，缺引用的 DSA-进阶优化-v21-20261219.md、三会话各自实际脚本、每会话预热/采样次数、输入种子和逐例分母。旧同名 v3 报告与 v21 的逐轮组织不可互推。 |
| DeltaNetChunkBwdOp | 原 PR #33 的后续公开分支未补 12-11 v3 采集程序与逐例原始日志，无法确认 warmup、采样数和标称峰值。第九例为 BT128 派生项，归档只有标签，精确 shape 和 seed 待补。 |
| DeltaNetChunkFwdOp | 老交付 #15 的 perf.json / perf_records.jsonl 仅有一个 2.2013 ms 标量，case 字段为空；工作区 k1.sh 与 bench_kernel_only.py 搜索无果。缺实际代表用例/选择过滤、预热和 read-flush 容量，现行团队清单不能填历史范围。 |
| DeltaNetRecurrentFwdOp | 旧 #42 head 只归档 Gate 2 CSV 和 correctness/results；没有工作区 reports/950pr-deltanet-v18-20261217 对应计时命令和预热次数。同 PR 的 bench_prof_vals_current_a5.jsonl 只适用 Amax 等其它运行。 |
| EngramDecodeFwdOp | 精确运行提交已确认。归档仅有 pytest 命令与每例捕获任务数量，不含 msprof 子命令。精确脚本的 TILEOPS_MSPROF_WARM_UP（默认 5）和 TILEOPS_MSPROF_LAUNCH_COUNT（默认 10）均允许覆写；不能用默认 10 解释这批观测的两/三条设备任务。待启动 stdout 或原 msprof 配置，部分缓存输出项已可按旧签名重建。 |
| EngramGateConvBwdOp | 归档报告明确 msprof 实测，但其 run.json 来源 c17ea4413213689a835ccc491328dbea5b0c691b 不在公开原仓可读取提交中。原 pytest 命令未记 msprof 实际 launch-count 与 warmup；需要原采集调用或启动 stdout。归档相近版本的 fixture 默认不能当成本轮证据。 |
| EngramGateConvFwdOp | 归档报告明确 msprof 实测，但其 run.json 来源 c17ea4413213689a835ccc491328dbea5b0c691b 不在公开原仓可读取提交中。原 pytest 命令未记 msprof 实际 launch-count 与 warmup；需要原采集调用或启动 stdout。归档相近版本的 fixture 默认不能当成本轮证据。 |
| FFTC2CFwdOp | 原 PR 与 #35 均未提供 bench5 原启动/环境配置。events 与 cont 保持各列，缺预热、实际缓存处理方法、cont 连发批量和总耗时到单次的归约。 |
| FusedTopKFwdOp | 原 PR 与 #35 均未提供 bench5 原启动/环境配置。events 与 cont 保持各列，缺预热、实际缓存处理方法、cont 连发批量和总耗时到单次的归约。 |
| GDNFwdOp | 原 PR 与 #35 均未提供 bench5 原启动/环境配置。events 与 cont 保持各列，缺预热、实际缓存处理方法、cont 连发批量和总耗时到单次的归约。 #59 为后来另一个 M8 性能窗口，确认了所测 138/198/199 以及 3 预热/7 次同步 Events 中位，PR 仍开放，只有新 kernel，不能用于补 #7/旧 11 例的 bench5。 |
| GLAChunkFwdOp | 原 PR 与 #35 均未提供 bench5 原启动/环境配置。events 与 cont 保持各列，缺预热、实际缓存处理方法、cont 连发批量和总耗时到单次的归约。 |
| GLARecurrentFwdOp | 旧 #51 仅归档 8 例汇总。证据目录 work/perf/out/ab-gla-b2acc2、当轮启动命令、预热和 read-flush 容量未入库。开头旧 512 MB / 5 预热 / 15 次另属早期优化方法，不能代填最终五次采样。 |
| GQADenseBwdOp | 原 #46 的 bench_ab_prof.py、同一轮内部原始样本及实际预热未归档。报告证明三轮中位，不能用 12-10 C75 的 3 次样本/轮推断 c87 内层参数。 |
| GQADenseWithLSEFwdOp | 旧已合并 12-17b 的 c42dada6 kernel 工作目录不可从旧仓/yyttt6 公布对象取回。原官方 Runner 的实际 events 启动、warmup 与连发配置未见。#61 有完整另一轮 profiler 配置但仍开放，不能补填 12-17b。 |
| GQAPagedFwdOp | 原 PR #34 已补全选择范围、五次采样、read-flush 和实际逐例计量分母；wrapper 调用的 work/perf/k1.sh、bench_kernel_only.py 未在旧 head 或作者公开 TileLang 分支归档。该轮预热、read-flush 实际字节数及原始启动种子待核。 |
| GQAVarlenFwdOp | 老交付 #15 的 perf.json / perf_records.jsonl 仅有一个 1.4337 ms 标量，case 字段为空；工作区 k1.sh 与 bench_kernel_only.py 搜索无果。缺实际代表用例/选择过滤、预热和 read-flush 容量，现行团队清单不能填历史范围。 |
| HadamardTransformFwdOp | 缺对应 Gate 2 执行命令或 warmup 字段。现可确认 A/B 各三轮、每轮 15 样本、缓存刷新 1 GiB、设备区间并集的计时及当前形状。 |
| MHADecodePagedWithKVCacheFwdOp | 归档仅有逐例汇总，引用的 mha_opt_v6_report.md 和原采集命令未在 ef3b39fd 跟踪树定位；实际预热、采样次数、输入种子和分引擎峰值完整定义未核实。 |
| MHCPostFwdOp | 归档仅有逐例汇总，引用的 MHCPost-深度诊断底料包-20261211/report.md 和原采集命令未在 ef3b39fd 跟踪树定位；实际预热、采样次数、输入种子和分引擎峰值完整定义未核实。 |
| MHCPreFwdOp | 缺实际预热/缓存和 cont 连发批量、重复组次数，以及源入口中每例输入参数。两个计时路径须保留独立标识。 |
| MLADenseBwdOp | 旧 run.json/benchmark.json 与 bench_mla_dense_bwd.py 确认 5 例真实配置、T_op 为 msprof launch Task Duration 之和。归档报告源 SHA eb7542de 未在工作区，打包 msprof 默认 warmup=5/launch_count=10 且允许环境覆盖，归档没有运行时覆盖字段；记录 sample_count=6 是发现的设备记录数量，不能视为采样次数。 |
| MLAKVCacheWriteFwdOp | 需 v9 三 session 的实际合并与离群阈值，以及原 bench_kernel_only.py/启动配置。现记录提供六个 manifest ID 与逐例最终净冷中位数。 |
| MLAPagedFwdOp | 旧交付引用的 bench_kernel_only.py 未随仓提交，交付 benchmark 是说明入口。缺该轮参数/seed、缓存大小与预热数配置；有逐例汇总的也不能据此还原剖析时间窗口。 此条仅有非逐例汇总，无法证明实际覆盖全部 manifest 项。 |
| MLAVarlenBwdOp | 交付引用的最终生产报告未在 ef3b39fd 定位；现存实验和较早 msprof 报告不是最终被引用那次。缺最终入口采样、预热、输入种子。 |
| Mamba2FwdOp | 缺 12-24 最终轮实际预热数、刷缓存容量和设备区间提取方式。另一个新版提交的 profiler 不能替代当轮。 |
| MergeAttentionStatesFwdOp | 缺 12-24 原 bench_kernel_only.py/命令或 config，需锁定实际预热与刷缓存大小、算子硬件计时边界及单例 5 次的减约方式。 |
| MoEExpertMLPFwdOp | 归档仅有逐例汇总，引用的 MoE-MBU90-分阶段优化-20261216.md 和原采集命令未在 ef3b39fd 跟踪树定位；实际预热、采样次数、输入种子和分引擎峰值完整定义未核实。 |
| MoEGroupedGemmFP8FwdOp | #52 冷启动 5 次采样配置的 warmup/实际入口尚未归档。其 PMU MBU 是物理计数协议，需独立解析窗口，不能用现有按声明字节估计的 MBU 替代。 |
| MoEGroupedGemmFwdOp | 缺对应 Gate 2 执行命令或 warmup 字段。现可确认 A/B 各三轮、每轮 15 样本、缓存刷新 1 GiB、设备区间并集的计时及当前形状。 |
| MoEPermuteAlignFwdOp | 交付引用的最终生产报告未在 ef3b39fd 定位；现存实验和较早 msprof 报告不是最终被引用那次。缺最终入口采样、预热、输入种子。 |
| MoEPrePermuteFwdOp | 缺实际预热/缓存和 cont 连发批量、重复组次数，以及源入口中每例输入参数。两个计时路径须保留独立标识。 |
| NSAVarlenFwdOp | 旧交付引用的 bench_kernel_only.py 未随仓提交，交付 benchmark 是说明入口。缺该轮参数/seed、缓存大小与预热数配置；有逐例汇总的也不能据此还原剖析时间窗口。 此条仅有非逐例汇总，无法证明实际覆盖全部 manifest 项。 |
| PagedKVCacheGatherFwdOp | V4 具体窗口可以追到 3 次，未在主仓与旧 #51 树找到对应原始 runner 调用或每例样本。不可把 V3 的中位数、512 MiB、预热口径直接接到 V4。 |
| SSDStatePassingFwdOp | 最后一次 5-rep retest 原始运行配置和每例采样没有在 #54 与主仓提供。Opt log 的较早 512 MB 零写及 3 warmup 不能用来填 read-flush 最终运行。 |
| SamplingFromProbsFwdOp | 旧 #6、#35 和主仓的交付均未找到保存本轮 bench5 调用的文件。通用 benchmark 存在不能证明 bench5 warmup、重复次数、cont 连发长度、cache 设置。新仓 S1 引用的 12-18 独立最好版 99.44% cont 未找到对应同一轮全量源包，不能取代 #35 12-14。 |
| SelectiveScanFwdOp | 两处性能文件均无逐例 ID、原始样本、运行命令、warmup 和 flush 字节数。本次实际跑过的性能用例无法从旧包与主仓区分。 |
| TopKSelectFwdOp | 两处性能文件均无逐例 ID、原始样本、运行命令、warmup 和 flush 字节数。本次实际跑过的性能用例无法从旧包与主仓区分。旧验收报告还把 0.06% MFU 与 50% 目标同时标成通过，不可移用该标签。 |
| TopPMaskFwdOp | 源引用 reports/TopP-深度诊断底料包-20261208/opt_deep_20261214/v8_topp_v8_report.md 未与交付入 Git；只找到其他轮的 warmup 与 10/15 次，无法确认 v8 实际重复数及逐 dtype 峰值。 |

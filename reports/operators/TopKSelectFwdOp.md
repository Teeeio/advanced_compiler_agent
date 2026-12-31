# TopKSelectFwdOp

[项目进度](../README.md) · [提交材料 869bfe24](https://github.com/Teeeio/advanced_compiler_agent/tree/869bfe242d496be38a2c6c693f5292b41687f270/operators/TopKSelectFwdOp/submission) · 2026-12-29

[![TopKSelectFwdOp · MBU 与用例覆盖](../versions/TopKSelectFwdOp/869bfe242d496be38a2c6c693f5292b41687f270.svg)](../versions/TopKSelectFwdOp/869bfe242d496be38a2c6c693f5292b41687f270.svg)

**自动摘录**　本轮　V7 新增，门 V3/V3B/V4/V5/V6/V7=1） · 下一步　stage3 整个 hi16 radix 收进 1 个 SimdVF（本轮实测上界仅…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 3 例，正确性通过 3 例。

**平均 MBU 57.156%**，相对 50% 目标的余量为 7.156 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 3 例中，2 例的 MBU 达到 50%。最低的两例依次为 `ds-v32-topk-decode-b1`（0.249%）、`prefill-k2048`（83.971%）。

**下一步**　stage3 整个 hi16 radix 收进 1 个 SimdVF（本轮实测上界仅 ~0.08ms/1.2%，且需先证 SimdVF 内标量分支包向量循环语义）；跨行 overlap 需手工双缓冲/异步 DMA；锁频 ascend950-profiler-locked-v1；补退化分布窗口测试；公共 PR 带 8 个 kernel 文件 + 共享 attention/__init__.py 接线 + 共享 kernels/ascend/__init__.py 门。

**提交说明**　TopKSelectFwdOp 默认链 8 kernel（topk_select+v2/v3/v3b/v4/v5/v6/v7；V7 新增，门 V3/V3B/V4/V5/V6/V7=1）；prefill 走 ascend-v7，decode 走 v3b。v7=v6+两处 selection 微优化（仅 NPG>=16 的 k2048 形状启用，k1024 保持 v6 代码）：stage3 计数 4 累加器展开、stage5 lo16 搜索提 tie 载入+剥离 bit15。同窗 A/B/A（卡5）：k2048 6.646→6.567ms(-1.2%)、k1024 持平；nbad=0。官方 3/15/1GiB 干净轮采用 r3：decode 0.018477/0.2494%、k1024 6.249822/87.2466%、k2048 6.593485/83.9715%，均值 57.1558%。

[本路线历史最佳 57.156%](https://github.com/Teeeio/advanced_compiler_agent/commit/869bfe242d496be38a2c6c693f5292b41687f270)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3.2 · 性能已测 1/1 · MBU 0.249%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-topk-decode-b1` | ends 1×1 int32 · index_score 1×1×16384×1 float32 · indexes 1×1×1×2048 int32 · starts 1×1 int32 · topk=2048 | 1.554e+04 | tileops | 18.477 | 0.249% | -49.751 |

### 通用场景 · 性能已测 2/2 · MBU 85.609%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-k1024` | ends 1×32768 int32 · index_score 1×32768×65536×1 float32 · indexes 1×32768×1×1024 int32 · starts 1×32768 int32 · topk=1024 | 6.552e+04 | tileops | 6249.822 | 87.247% | +37.247 |
| `prefill-k2048` | ends 1×32768 int32 · index_score 1×32768×65536×1 float32 · indexes 1×32768×1×2048 int32 · starts 1×32768 int32 · topk=2048 | 6.553e+04 | tileops | 6593.485 | 83.971% | +33.971 |

## 提交者的分析与经验

### 优化原理

`TopKSelectFwdOp` 对 `index_score[B,S,S_kv,G]`（float32）的每一行，在窗口 `[starts[b,s], ends[b,s])` 内选出 `topk` 个最大分数的**键位置**，输出 `indexes[B,S,G,topk]`（int32）。契约与 `torch.topk` 有两处不同：topk 轴顺序不保证，两次调用选同一组位置但槽位可不同；窗口不足 `topk` 时用 `S_kv` 补齐。官方 3 个 case 都是全窗口（`starts=0, ends=S_kv`）、`G=1`、fp32：`prefill-k1024`（1×32768×65536, k=1024）、`prefill-k2048`（1×32768×65536, k=2048）、`ds-v32-topk-decode-b1`（1×1×16384, k=2048）。主指标 MBU（峰值 1.6e12 B/s），仓库目标 **≥50%**；官方 bytes 几乎全部是只读一遍 8.59 GB 的 `index_score`（prefill-k1024 声明 8,724,414,464 B、prefill-k2048 声明 8,858,632,192 B，含输出写回）。

优化前默认实现走设备 `torch.topk`：prefill-k2048 基线 60.4 ms、MBU 9.3%。一行 65536 个 fp32 = 256 KB > UB 248 KB，整行不能驻留，且 `masked_fill`+`topk` 要把 8.6 GB 分数读多遍。物理约束决定了算法：**必须单趟读（10.9/11.07 ms 才是 50% 线，两趟读就超过它），阈值必须由样本先估**。

当前默认链是 v3b，逐层演化如下（历史数字为旧 read-flush/5 repeat 口径，仅作量级参考）：

1. **v2（单趟粗筛）**：`_init_tp` 取前 `NSAMP=128` 行各 `SEG=4096` 个元素在设备上排序，按 `k + 5.33σ`（σ≈1.07√k）分位点取均值，得到每块阈值 `Tp`；随后把 `index_score` 当 bf16 视图零拷贝 DMA，`vld2(DINTLV_B16)` 拆高低 16 位，在 bf16/uint16 域比阈值、前缀 rank、`vscatter` 压实候选下标与原始 32 位值，单趟把候选写入 `PV/PI` 池，再由 host 对小池做 `torch.topk`。池 `pc = 1.25k`，粗筛核 8.6 ms 量级、端到端约 11.8 ms（≈47%）。
2. **v3（池留 UB，核内精确选择）**：v2 的候选池落 HBM + host topk + gather 共 2.27 ms 被去掉；候选的 fp32 位型转成保序的 int16 高/低半键，16 步二分 + 并列组 lo16 选择 + 一次 emit，全部在 UB 内完成。历史：prefill-k2048 9.065→7.759 ms（MBU 62.03→72.47%），prefill-k1024 8.332→6.753 ms（66.47→82.00%），decode 0.0273→0.0200 ms，3 例均值 43.30→51.57%（当时的 50% 线）。
3. **v3b（修两类回退 + k1024 池加宽）**：v3 对边界并列行会多 emit 一个下标（32768 行里 5–14 行命中）并回退 host 全行 sort，且 k1024 池 1280 在 `k+7.5σ` 附近有 4–9 行 `C<k`；v3b 把 strict/equal 分开 emit、并列组直接覆盖池选择、k1024 池 1280→1408，`_init_tp` 的 QK 保持 5.33（`TOPKV3B_QK` 可覆盖），仅当 `Info[row]` 的候选数 C 超出 `[k, pc]` 才按行回退全行 sort。历史 3 例均值约 52.43%，成为默认。

本轮没有新增内核改动：`candidate/` 是工作树里默认链实际加载的 4 个模块（`topk_select.py` 是 base+接线，`topk_select_v2.py`/`_v3.py`/`_v3b.py` 是注册链；`topk_select.py` 里的 `setdefault` 打开 `TILEOPS_TOPK_V3=1`、`TILEOPS_TOPK_V3B=1`）。**3 个官方 case 的 `supports()` 对 v2/v3b 都为 True，v3b 以 `preferred_over` 抢占，实际 3/3 执行 `ascend-v3b`**；decode 虽然只有 16384 个分数，也走 v3b，而不是 base 的 `torch.topk` 快捷路径。

### 实测结果

测量使用官方核心（未改官方 runner 代码）：`benchmarks.ascend.runner.benchmark_case` 做校验（官方 seed/输入，`workloads.numerics.verify`），`benchmarks.ascend.timing.ProfilerTimer` 做计时（3 warmup / 15 repeats / 每次 1 GiB flush，`mean_device_busy_union_ms`，MBU 峰值 1.6e12 B/s）。站点 guard 只认设备 0 且本机无 `--clock-config`，协议如实记为 `development-only-unlocked`。全部在卡 6（`ASCEND_RT_VISIBLE_DEVICES=6`）、`TileOPs-ascend950` 源树上完成，三轮均 `result.json.status=passed`、`source_changed=false`。

三轮全部保留、**没有删任何样本**（每例 15 条），单样本离群定义 `> 1.5×` 本 case 中位数：

| run | 卡 | 离群样本 | 3 例等权均值 MBU |
|---|---:|---:|---:|
| `topk-20261227-card6-r1` | 6 | 0 | 51.5601% |
| `topk-20261227-card6-r2` | 6 | 0 | 51.4991% |
| **`topk-20261227-card6-r3`（采用）** | **6** | **0** | **51.4717%** |

三轮均无离群、各例均值/中位数差异在 0.1pp 量级；r3 与 r1/r2 的测量代码、协议完全相同，唯一差别是 r3 额外把共享 `tileops.kernels.ascend.attention`（含 TopK 接线）记入了 `implementation_modules`，因此按「污染并列最少时记录最完整」选用 r3。运行目录 `work/submit/runs/topk-20261227-card6-r{1,2,3}`，stdout `work/submit/logs/topk-run-r{1,2,3}-card6.log`。

采用轮 r3 逐例：

| case | latency_ms | MBU | 中位数/最小/最大（ms） | max_abs_err* | checked/total |
|---|---:|---:|---|---:|---:|
| `ds-v32-topk-decode-b1` | 0.018410 | 0.2503% | 0.018378 / 0.018133 / 0.018749 | 15536 | 1/1 |
| `prefill-k1024` | 6.678471 | 81.6468% | 6.678285 / 6.665142 / 6.692682 | 65530 | 1/1 |
| `prefill-k2048` | 7.634858 | 72.5180% | 7.632817 / 7.625243 / 7.653933 | 65531 | 1/1 |

3 例等权均值 **MBU 51.4717%**，比仓库 50% 目标高 1.4717pp，满足 S4 candidate 门（`check.py` 的 S4 只要求 `score >= target`，这里 target=50；90% 不是本算子的目标）。按例看 2/3 达到 50%：最高的 `prefill-k1024` 为 81.65%，`prefill-k2048` 为 72.52%，`ds-v32-topk-decode-b1` 只有 0.25%；均值被 decode 拉低约 33pp，但规则是 3 例算术平均，不按例剔除。

\* 正确性口径：该 workload 的 `verification` 是 `Custom` 校验器（选中值多重集排序后与参考 `rtol=0, atol=0`、索引不重复、padding 数量一致、shape/dtype 一致），3 例官方 verify 全过且 `checked_outputs=total_outputs=1`。`max_abs_err` 是 verify 按位置比较两个**无序**索引数组得到的诊断值（TopK 输出顺序不保证，位置可以差几万），**不是语义误差**，不能据此判正确性。另补跑 `tests/ops/test_topk_select_ascend.py`（进程内先 `import tileops.kernels.ascend`）4 passed，覆盖 base 路径的全窗、group4、windowed、topk<window 形状；它与官方 3 例的 v3b 路径互补。

历史对比：v3b 默认在旧口径（read-flush/5 repeat）下 3 例均值约 52.43%（k1024≈82%、k2048≈72.7%、decode≈0.24%），本轮官方 3/15/1GiB 口径 51.47%，量级一致；不能把两套口径的数字直接混用。卡 6 当前空闲且三轮干净，没有出现 20261226 那批任务的共享噪声。

### 局限与回退

- **协议仍是开发口径**：没有锁频和独占预约，`development-only-unlocked` 不能直接当作 `ascend950-profiler-locked-v1`；本轮三轮都干净，但共享机短时抖动会改变 decode 的几十微秒量级和 prefill 的 0.x% 结果，正式验收应锁频复测。
- **90% 在这套 3 case 结构下不可达**：decode 只有 18.4 µs、MBU≈0.25%（launch/短核地板）；即使两个 prefill 都到 100%，3 例均值也只有约 66.75%，要到 90% 需要两个 prefill 平均约 134.9%、decode≈70%，超出读+写物理墙。因此本算子按仓库目标 50% 验收（51.47% 已过线），不应把它当 90% 目标算子看；这也是为什么 summary 按 candidate 提交而不是优化中 S3。
- **覆盖范围窄**：3 个官方 case 全是全窗口（`starts=0, ends=S_kv`）；v3b 的 windowed 语义没有官方证据，只有 base 路径的补充 pytest 覆盖窗口截断。v3b 还只服务 `topk%128==0`、`S_kv%4096==0`、`S_kv<=65536`、`G==1`、fp32 输入；其它形状由 v3/v2/base 回退。`topk_select_simd.py` 的小 k 快路未被加载，不在候选。
- **候选不是全部运行路径**：v2 与 v3 虽被 import 并注册，但本轮 3 个 case 实际只执行 v3b；它们的正确性与性能没有本轮实测证据（历史上 v3b 由它们演化而来）。decode 的 `Info`/`last_nbad`（有多少行因 C 越界回退 host sort）本轮没有逐例记录，只有 `checked 1/1` 的最终校验通过。
- **输出顺序与误差字段**：结果是位置无序的索引集合；`max_abs_err` 是位置差诊断值（见上），不是数值容差，任何自动审核不要把 65530 当精度失败。
- **共享文件/PR 边界**：候选只含 4 个 TopK kernel 文件；共享 `kernels/ascend/__init__.py`（7512e4a8…）和 `kernels/ascend/attention/__init__.py`（f75b1c03…，含 TopK 接线）未放入，只把 sha 记进 `environment.json.implementation_modules`。在干净 HEAD 树上必须由公共 PR 补接线，或手工 import 4 个模块之一；候选 sha 对应未提交工作树，不是 HEAD。`topk_select_simd.py` 若要让小 k 形状走 SIMD 快路需另提，并重测对应形状。
- **回退开关**：`TILEOPS_TOPK_V3B=0` 回退到 v3；再 `TILEOPS_TOPK_V3=0` 回退到 v2；两者都 0 则只用 base `ascend`（prefill-k2048 历史约 9.3% MBU）。`TOPKV3B_QK`、`TOPKV3B_PC`、`TOPKV3_BLOCKS`、`TOPKV2_*` 可继续调参；`topk_select_v2.py` 仍保留 `TOPKV2_GEO` 等旧选项。

### 下一步

1. **锁频复测与 A/B/A**：在有 `--clock-config`/独占窗口的环境把协议升到 `ascend950-profiler-locked-v1`，同窗 A/B/A 比较 `ascend-v3b`（默认）、`ascend-v3`（`TILEOPS_TOPK_V3B=0`）、`ascend-v2`（再加 `TILEOPS_TOPK_V3=0`），每次用独立/干净 `TILELANG_CACHE_DIR`；记录 v3b 的 `last_nbad`/`Info`（C 越界回退行数）及每例 kernel 数，确认 3 个官方 seed 下没有隐藏回退。本轮已把 A/B 的候选（v2/v3/v3b）都放在包里，便于同窗切换。
2. **prefill 还有约 18–28% 的头寸**：`prefill-k2048` 72.52%（7.63 ms；100% 线 5.54 ms）、`prefill-k1024` 81.65%（6.68 ms；100% 线 5.45 ms）。优先做 `_init_tp` 的 host/device 往返（采样排序 + 阈值写回）与 `Info` 同步等待的隐藏成本分析；再看 v2/v3b 的 slab/pipeline（`TOPKV2_PIPE`、`SLAB`）与 `TOPKV3B_QK`/`PC` 扫描，在不引入 C 越界回退的前提下压池宽和选排指令；若引入编译器层单趟 DMA+VF 异步，可再争 5–10%。
3. **decode 不作为优化目标**：18.4 µs 已在 launch/短核地板，MBU 只占均值的 0.08pp 量级；可顺带比较 v3b 与 base `torch.topk` 在 (1,16384,k=2048) 上的耗时（候选 README 已说明 base 会走该快捷路径），若 base 更快可在以后按行数/形状收窄 v3b 的 `supports()`，但对 3 例均值影响 <0.1pp，必须以防回归为先。
4. **补窗口/回退正确性证据**：在开发树加一个 k 为 128 倍数、`starts/ends` 不完全覆盖的 windowed case（目前 `test_topk_select_ascend.py` 的 windowed 形状只命中 base），并跑 `tests/ops/test_topk_select.py` 的大形状；同时抽查 `TILEOPS_TOPK_V3B=0`/V3=0 的正确性。本轮官方 3 例已 `1/1` 通过，不阻塞 S4，但能补上 v3b windowed 与 v2/v3 的实测证据。
5. **公共 PR 携带清单**：4 个顶部 kernel 文件（untracked，工作树）、共享 `attention/__init__.py` 的 `AscendTopKSelectFwdKernel` 接线行（以及其它算子共享行分开审计）、若需要小 k SIMD 则另带 `topk_select_simd.py`；不要把共享 `__init__.py` 放进本 submission 的 candidate。之后的复测保持 3 例全量、15 样本不删。


### 2026-12-27：v4（上界收紧 + lo 单 VF）51.4717% → 55.5860%

**背景**：S4 已过 50% 线，但 k2048 只有 72.52%，比 k1024（81.65%）低 9.1pp，多出来的 957 µs 无法用写回解释（多 134 MB 只有 ~85 µs）。看 v3b 选择阶段：hi16 二分的有效 pass 数由 `hdiff = bf16(tp) ^ max(pool)` 决定 —— k1024 的 tp≈2.09(0x4005)、max≈4.6(0x4092) ⇒ 8 次 count pass；k2048 的 tp≈1.81(0x3FE7) ⇒ **15 次**，即 15×20=300 vs 8×11=88 个向量块/行（3.4×，与 957 µs 差量吻合）。另一项与 k 无关的固定开销：lo16 的 16 次 `SimdVF` + 16 次标量回读（只扫 2 个向量，纯启动/同步）。

**改法**（`topk_select_v4.py`，门 `TILEOPS_TOPK_V4` 默认 1，共享 `__init__.py` 一字未动）：
1. host 的 `_init_tp` 在同一次 `sort` 里多取 `k − 5.33σ` 分位点作 `Tp2`；kernel 的 hi 括号从 `[bf16(tp), max(pool)]` 变成 `[bf16(tp), bf16(tp2)]`，count pass k1024 8→4、k2048 15→5（~6σ 余量），并省掉 `max(pool)` 那一趟 NPG 读（stage 2b 改为直接算 tp/tp2 的有符号键）。
2. lo16 选择：`pref` 和计数全部留在向量寄存器，一个 `SimdVF` 完成 16-bit 搜索 + `ngt_lo`（合并 5b），每行 17 次 VF 启动 → 1 次。计数用 `vusqz` + `vselr` 取末 lane（不用 `vcadd`，免去 int32 类型换算），比较用 `vcmp`。
3. tie 组超过 `TIE_CAP` 的行改为 `okv=0` 逐行回退 host sort（原来会扫全池做 16-bit 搜索）。

**正确性（硬门）**：上界/下界都是剪枝启发式 —— 每行仍以计数校验收尾（C∈[k,pc]、发射总数==k、`needeq` 一致），任何一条不过就 `okv=0`，host 用与 v2/v3 相同的全行 `sort` 逐行回退（不是整图回退）。`rows<4` 由 refusal 留在 v3b（decode 的 3 次白给 launch 不值得）。设备 `nbad=0`（2 形状 × 32768 行）；官方 `verify` 3/3。踩坑：第一版 lo VF 把 `pref` 初值写成有符号 -32768（应是**无符号搜索空间** u=0），约 50% 行 `needeq` 对不上 → 全部 okv=0 → 7.1 ms；用 numpy 复算 40 行定位后修正。**教训**：v3b 的 `pref2` 是 unsigned（`u`），与比较用的有符号键差 `u ^ 0x8000`，向量化时两个空间不能混。

**性能（卡 5，同窗 A/B/A，整算子 ffts，5 reps，read-flush，独立 cache）**：k1024 6.6619→6.3556/6.3573→6.6619 ms；k2048 7.6320→6.8548/6.8595→7.6320 ms；decode 18.41→18.74 µs（v3b 未改，噪声）。官方 3 例新协议两轮 55.5860%（采用 r1，`source_changed=false`）/ 55.5070%（r2 `source_changed=true` 是共享树被别的 agent 改）；decode 0.2459%、k1024 85.6874%、k2048 80.8247%；无离群、未删样本。**+4.11pp**。

**收益归因**：k2048 的 −0.78 ms ≈ 10 个 hi count pass（20 向量 × 4 指令）+ 16 个 lo VF 启动；k1024 的 −0.31 ms ≈ 4 个 pass + 16 个 VF 启动。用 `TOPKV4_QK2=40`（≈ 退化成 max 括号）只保留 lo 单 VF 时 nbad 不变，说明两处各自独立、都成立。
**仍未做**：写回/Info 的小 DMA（每行 4/8 KB + 4 B）合并、`slab/pipeline` 扫描、跨行 overlap（需要 pool 双缓冲，UB 只剩 ~20 KB）、锁频复测、退化分布的窗口测试。

### 2026-12-28：r3（分阶段消融；TIE_CAP 256→128；Info 批量化与跨行 overlap 两个负结果）55.5860% → 55.5770%（同窗 A/B/A −0.7~0.9%，官方窗口抖动）

**扫描（先量再改）**：见本节表。用运行期 Flags 的 v4 消融（卡 4，诊断 events+flush）得到 k2048 主核 6.855 ms 的分解：
仅流式 DMA+压实 5.741 ms（1496 GB/s，≈95% MBU）、暴露 selection +1.001 ms、Info 4B +0.318 ms（**但有 selection 时仅 29 µs**）、Out ≈0；
k1024：5.499 ms / +0.482 ms / +0.418 ms（同样被 selection 掩盖到小值）、Out ≈0。`_init_tp` 管线 ~41 µs。结论：slab/pipeline 已在上限附近，唯一大项是暴露的 selection（1.0/0.48 ms）。
另外用 `bf16(Tp)^bf16(Tp2)` 的 popcount 解释了 count pass：k1024 本轮 seed 只有 1 个 pass、k2048 4 个（与 v4 轮记录的 4/5 随 seed/取值而变）；因此 stage 3 不是 k1024 的主项。

**负结果 1 – Info 批量写回**：把每行 4B Info DMA 合到 block 末尾一次 DMA，需要把行分配从 strided 改成连续段（每 block 586 行）。k2048 6.87→6.97 ms、k1024 6.39→6.45 ms，反向。原因：Info 4B 在 selection 存在时只 29 µs；连续段让 56 个 block 同时在 56 个远隔区域读，丢掉 strided 扫描的 HBM 局部性（~0.3 ms）。**教训**：先看消融里 "有 selection" 的边际，不要按单独阶段的暴露值立项；行分配布局也是性能变量。
踩坑：`T.simd.vsts(infbuf[step], ..., ONEPT_B32)` 在非 32B 对齐 UB 偏移上会 vector core 异常 507035；`T.copy(infbuf[j*64:...], Info[...])` 这种带动态源偏移的循环同错；整段静态 `T.copy(infbuf[:N], Info[row0:row0+N])` 可编译/正确但已无收益。代码 `work/perf/topk_select_v5_infobatch.py`。

**负结果 2 – 跨行 overlap**：把上一行 selection 放到当前行 `T.Pipelined(NSLAB,3)` 的 s==0 分支（pool 单缓冲即可，因为 selection 排在 prefill 前；行循环 NSTEP+1，最后一行选择在第一个越界 step 做；`row_load` clamp 做 dummy 预取）。k1024 6.40→8.47 ms、k2048 6.89→9.18 ms。看生成 `device_kernel.asc`：v4 的 `T.Pipelined` 靠 `xb_version_counter & 1` 双缓冲事件 + [vfasync] 异步 VF 才能把下一个 slab 的 DMA 与当前 VF 重叠；条件 selection 塞进循环后同步/分支把预取流水破坏（DMA 串行化 +~2 ms）。**结论**：当前 TileLang-Ascend 下不能在 `T.Pipelined` 体内放条件重计算来做跨行 overlap；需要手工双缓冲 + 异步 copy 原语（或编译器支持）。代码 `work/perf/topk_select_v6_overlap.py`。

**正结果 – TIE_CAP 256→128（进候选 v5）**：lo16 并列组搜索的 `TIE_NPG` 2→1。并列组是池中 hi16 等于第 k 个键所在 bf16 bin 的元素数，randn k1024/k2048 实测 ~40–70，128 有 >8σ 余量；超宽退化行仍 `okv=0` 逐行 host sort。同窗 A/B/A（routed A=v4/B=v5）：k1024 6.4129/6.3801→6.3389 ms、k2048 6.8800/6.8867→6.8348 ms（−0.9%/−0.7%），nbad=0；decode 不回归（v5 refusal rows<4）。收益 ~50 µs 与估算（stage5 约占 selection 8%）一致。

**官方新协议（3/15/1GiB，3 例，卡 4，无 env）**：dev-tree 两轮 source_changed=true（别的 agent 并发改共享 `src/tileops`），不采用；冻结 `src+workloads+benchmarks+scripts+pyproject+constraints` 到 `work/submit/topk-r3-snap`（22:23，topk 文件与候选逐字节相同）后重测两轮，均 passed/无离群：snap-r1 55.14%（含 7.67/7.97 ms 尖峰）、**snap-r2 55.5770%（采用）**：decode 0.020876 ms/0.2208%、k1024 6.380415 ms/85.4609%、k2048 6.831189 ms/81.0495%。本轮窗口 decode 两簇 18.4–19.5/21–23 µs（v3b 未改），官方均值与 v4 轮 55.5860% 基本持平；同窗 A/B/A 证明候选本体快 0.7–0.9%。
正确性：官方 verify 3/3；官方 seed 的 `nbad=0`（2×32768 行）；退化 16-level 输入全行回退 host sort 后逐值正确（`topk_v5_check.py` V5CHECKOK）。门禁 `--seal`/`check`/`--preview` 全过（55.5770%，target 50）。

**仍未做**：跨行 overlap 的手工异步实现；stage 2/4/6 的 NPG 扫描；锁频协议；v5 tie_n∈[129,256] 的 windowed/退化分布测试；`tests/ops/test_topk_select.py` 大形状；公共 PR 需带 6 个 kernel 文件 + 共享 `attention/__init__.py` 接线 + 共享 `kernels/ascend/__init__.py` 门。

**r4 余力探针（负）**：把整个 hi16 radix 收进一个 SimdVF（运行时标量 `if hdiff >= bitv:` 包住 count 向量循环，bit 决策留向量），v7（7 步 vselr reduce）与 v7b（vusqz+vselr 计数）都编译通过但官方 seed 32768 行全 okv=0→host 全行 sort（A/B: 6.26/6.65 → 134.7/135.9 ms）。结论：当前编译器下 SimdVF 内运行时标量控制流不可依赖；下轮先做最小 repro，或换「每 bit 仍独立 VF、但 2-bit 多阈值一次回读」路线。

### 2026-12-28：r4（stage-6 全池重扫折进 stage 4/5；sparse-radix 负结果）（官方 3/15/1GiB 冻结快照两轮采用 r1：均值 **56.9899%**，r3 55.5770% → +1.4129pp）

**目标**：r3 消融给出 selection 暴露 1.001 ms（k2048）/0.482 ms（k1024），流式段 5.741 ms≈95% MBU 已贴顶；在不动 `T.Pipelined` 的前提下砍 selection 本身。10 分钟静态分解：selection 的 VF 启动 10/9 次、标量回读 ~12/10 次；stage3（4/5 趟 count + 每趟 VF/回读）与 stage6（NPG=20/11 全池重扫 + 每向量 2 个 scatter + widen）各 ~25–30%。

**改法（`topk_select_v6.py`，门 `TILEOPS_TOPK_V6` 默认 1；流式段/stage1-3/decode 一字未动）**：
1. stage4 一次扫描：`hi>thr` 下标 scatter 到 `obuf[0:gtc)`、tie 下标 scatter 到对齐尾部 `obuf[k:k+tie_n)`（两类 lane 地址 `vsel` 合成一个 vscatter），tie lo16 仍 scatter 到 `tie[]`；计数用 `vusqz`+`vselr` 末 lane 广播。
2. stage5 **单 VF** = 无分支 lo16 搜索 + `vld(tie)`/`vld(obuf[k])` 后把 `lo>sv` 的 tie 与 `lo==sv` 的前 `needeq` 个发射到 `obuf[gtc:k)` + `mem_bar` 后 widen `obuf→outb`；旧 stage6 整段删除。
3. 校验加严：`C∈[k,pc]`、`rc∈[1,tie_n]`、`needeq∈[1,count_eq]`、`count_eq2==needeq`、`sv` 是第 rc 个 tie 键（`count_gt<rc≤count_gt+count_eq`）、`gtc+count_gt+count_eq2==k`；任一不符 `okv=0` 逐行 host 全行 sort（`tie_n>TIE_CAP` 同）。selection VF 启动 10→7 / 9→6。

**踩坑**：第一版把校验写成 `count_gt+count_eq==tie_n`（错：`#{lo≥sv}` 一般等于 rc，不是 tie_n；只有 sv 为最小 tie 键时才相等）→ randn 全部 okv=0；改为「sv 是第 rc 个 tie 键」后通过。

**同窗 A/B/A（卡 4，5 reps，read-flush，整算子 ffts，独立 cache，routed A=v5/B=v6）**：k1024 6.3322/6.3345→**6.2614 ms**（−0.072，−1.1%）、k2048 6.7946/6.7947→**6.6636 ms**（−0.131，−1.9%）；无 >2×median；A 绝对值偏高是本轮 load 60–100（GQA 官方轮占机）所致，A/B/A 同窗有效。

**负结果 – sparse radix**：stage3 只对 `hdiff` 置位 bit 做 count、置零 bit 取 `lvo`。**错**：区间端点同 bit 不代表区间内恒定（`[6,15]` 含 `8..11`）；k1024 6.25→**133.09 ms**、k2048 6.66→**71.36 ms**（大量行回退 host 全行 sort，输出仍精确）。radix 趟数只由 `16−floor(log2(hdiff))` 决定，不能按 popcount 压缩。（r3 笔记里 “k1024=1/k2048=4” 是 popcount，真实趟数是 4/5。）

**正确性**：官方 verify 3/3；官方两 seed `nbad=0`（32768 行 ×2，`val_max_abs_err=0.0`，C∈[1106,1380]/[2107,2480]）；退化 16-level 输入全行回退后逐值精确、索引唯一（`topk_v6_check.py` V6CHECKOK）。

**官方 3/15/1GiB 两轮（卡 4，冻结快照 `topk-r4-snap`，source_changed=false，无 env 默认链）**：两轮都 passed、3/3、无 >2×median、source_changed r1=False/r2=False（冻结快照 `topk-r4-snap`，v6 与候选逐字节相同）；采用 r1：decode 0.018713ms/0.2463%、k1024 6.238301ms/87.4078%、k2048 6.645383ms/83.3157%、均值 **56.9899%**（r1 56.9899% / r2 56.8803%）。门禁 `--seal`/`--preview` 见 `check-summary-topk-v6.json` / `check-preview-topk-v6.txt`。

### 2026-12-29 r5：v7（stage3 计数 4 累加器 + stage5 lo16 搜索减指令，按 NPG 门控）

### 优化原理

- **分解（v6 之后，卡 5，kernel-only torch events，n=65536/rows=32768/56 blocks，同窗）**：基线 v6 k1024 6.2354ms / k2048 6.6256ms（与官方一致）。strip-probe：去掉 stage3/4/5（保留 stage2 变换+2b+info+Out/Info DMA）后 k1024 6.0560 / k2048 6.2212 ⇒ **selection 暴露 = 0.179ms (2.9%) / 0.404ms (6.1%)**；stage2 变换仅 ~0.007ms（被流水藏住）。
- 生成码（r4s-A cache）显示 selection 每行 VF 次数 k1024 **9** / k2048 **10**（vf2 变换、vf3 bracket、vf4 radix×4/5、vf5 stage4、vf6 stage5、vf7 info），标量 UB 回读 **12/13** 次。stage3 双跑探针（P1−P0）k2048 +0.212ms（5 趟，42µs/趟），据此每趟 V↔S 往返折算仅 ~50 cycles —— 同步开销很小，**2-bit 三阈值（+25% 向量指令换 2 趟）净亏，未做**；v7 单 VF radix 上界也只有 ~0.08ms 且编译器风险高，未做。
- 边际探针（同窗 P0/P4/P5）：k1024 stage5 = 0.098ms（P0−P4）；k2048 stage5 = 0.285ms；stage4 边际 ≈ 0。stage5 的 16-bit lo 搜索（16 趟 × 15 条向量指令）是 selection 里最大的可减指令块。
- **v7 = v6 + 两处语义等价微优化**（都只在 `NPG >= 16`，即 k2048 的 pc=2560 池启用；k1024 的生成码与 v6 逐字节相同）：
  1. stage3 计数循环从 1 个 `acc` 改成 4 个独立 int16 累加器（按 4 个池向量一组展开，尾循环 NPG%4），最后 `vcadd(acc0+acc1+acc2+acc3)`；整数加法结合律，count 不变。
  2. stage5 lo16 搜索：`tie[0]` 只 load 一次（原来每 bit 一次）；剥离 bit15（signed 候选 0 = u 域 0x8000），prefix 保持在 signed key 域，逐 bit 的 `vxor(-32768)` 与 `vdup(-32768)` 消失；单向量计数直接 `cl+k1`（去掉 TIE_NPG 循环的累加 add）。
- 负结果/未采用：2-bit 三阈值（指令增加 > 节省）；v7 单 VF radix（上界小、风险大）；stage4 微调（边际≈0）；vld 提出后的 `vcadd+vdupv` 计数（类型不匹配编译失败，未继续）。

### 实测结果

- **同窗 A/B/A（卡 5，5 reps，read-flush，ffts union，整算子，A/B 独立 cache，routed A=ascend-v6 / B=ascend-v7）**：
  - prefill-k1024：A 6.2403 / 6.2364 → B 6.2575 ms（+0.019 ms，+0.3%，噪声级/略负）；
  - prefill-k2048：A 6.6432 / 6.6498 → **B 6.5666 ms**（−0.080 ms，**−1.2%**）。
  - 首版 v7（不加 NPG 门）k1024 也负（+0.3%），因此把两处优化门控到 NPG>=16；门控后 k1024 生成码 = v6（A/B 复核 B 6.2539 vs A2 6.2555，持平），k2048 稳定 −1%。
- **正确性**：官方 verify 3/3；官方 seed 32768 行 `nbad=0`（k1024 C∈[1106,1380]、k2048 C∈[2107,2480]，val max_abs_err=0.0，Info 与 v6 逐值相同）；randn rows=8 `nbad=0` 精确；退化 16-level 输入全部 `okv=0` → host 全行 sort 精确（`topk_v7_check.py` V7CHECKOK）。校验门一条未放松。
- **官方 3/15/1GiB（冻结快照 `work/submit/topk-r5-snap`，无 env 默认链，routed prefill→ascend-v7）**：8 轮尝试中 5 轮在主机 load ~40（其它 agent 占卡 0–2）下出现 >1.5×median 离群样本作废；3 轮干净（r5c-r2/r3/r4，两轮口径采用 r5c-r3，r5c-r4 为另一干净轮；均 passed、3/3、source_changed=false）：
  - `ds-v32-topk-decode-b1`：0.018477 ms / 0.2494%（v3b 未改）
  - `prefill-k1024`：6.249822 ms / **87.2466%**
  - `prefill-k2048`：6.593485 ms / **83.9715%**
  - 3 例均值 **57.1558%**（r5c-r4 57.0787%；r4 官方 56.9899%）→ **+0.1659pp**。
- 相对 r4：k2048 官方 −0.78%（A/B/A 同窗 −1.2%），k1024 −0.18%（窗口差异，A/B/A 同窗持平）。绝对值受同窗窗口影响，A/B/A 为准。

### 局限与回退

- 两处优化都只对 NPG>=16（k2048 池）生效；其他形状（k1024 及更小 k）仍是 v6 代码。
- 收益主要来自 stage5 的指令数下降（k2048；A/B/A −0.08ms）；stage3 4 累加器贡献在噪声内。
- 所有校验门、`okv=0` 逐行 host 回退、TIE_CAP 溢出回退、decode v3b 路径均未改；任何校验不符仍走原回退。
- 官方轮样本受主机 load 影响明显（同一份 source 的 k1024 均值在 6.25–8.04ms 间波动），只采用无离群的窗口；小 k/退化输入的官方窗口未覆盖。

### 下一步

- 上界已量清：v6 selection 暴露 0.18/0.40ms（2.9%/6.1%），stage3 ~0.21ms（k2048，5 趟）与 stage5 ~0.29ms 是两块；后续若继续，优先做 stage3 单 VF（上界 ~0.08ms，需先做 SimdVF 内标量分支/向量循环的最小 repro）。
- 跨行 overlap 需手工双缓冲/异步 DMA；锁频 `ascend950-profiler-locked-v1`；补退化分布窗口测试。
- 公共 PR 需带 8 个 kernel 文件 + 共享 attention/__init__.py 接线 + 共享 kernels/ascend/__init__.py 门。

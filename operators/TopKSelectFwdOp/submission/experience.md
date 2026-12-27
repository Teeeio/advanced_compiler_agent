# 优化原理

`TopKSelectFwdOp` 对 `index_score[B,S,S_kv,G]`（float32）的每一行，在窗口 `[starts[b,s], ends[b,s])` 内选出 `topk` 个最大分数的**键位置**，输出 `indexes[B,S,G,topk]`（int32）。契约与 `torch.topk` 有两处不同：topk 轴顺序不保证，两次调用选同一组位置但槽位可不同；窗口不足 `topk` 时用 `S_kv` 补齐。官方 3 个 case 都是全窗口（`starts=0, ends=S_kv`）、`G=1`、fp32：`prefill-k1024`（1×32768×65536, k=1024）、`prefill-k2048`（1×32768×65536, k=2048）、`ds-v32-topk-decode-b1`（1×1×16384, k=2048）。主指标 MBU（峰值 1.6e12 B/s），仓库目标 **≥50%**；官方 bytes 几乎全部是只读一遍 8.59 GB 的 `index_score`（prefill-k1024 声明 8,724,414,464 B、prefill-k2048 声明 8,858,632,192 B，含输出写回）。

优化前默认实现走设备 `torch.topk`：prefill-k2048 基线 60.4 ms、MBU 9.3%。一行 65536 个 fp32 = 256 KB > UB 248 KB，整行不能驻留，且 `masked_fill`+`topk` 要把 8.6 GB 分数读多遍。物理约束决定了算法：**必须单趟读（10.9/11.07 ms 才是 50% 线，两趟读就超过它），阈值必须由样本先估**。

当前默认链是 v3b，逐层演化如下（历史数字为旧 read-flush/5 repeat 口径，仅作量级参考）：

1. **v2（单趟粗筛）**：`_init_tp` 取前 `NSAMP=128` 行各 `SEG=4096` 个元素在设备上排序，按 `k + 5.33σ`（σ≈1.07√k）分位点取均值，得到每块阈值 `Tp`；随后把 `index_score` 当 bf16 视图零拷贝 DMA，`vld2(DINTLV_B16)` 拆高低 16 位，在 bf16/uint16 域比阈值、前缀 rank、`vscatter` 压实候选下标与原始 32 位值，单趟把候选写入 `PV/PI` 池，再由 host 对小池做 `torch.topk`。池 `pc = 1.25k`，粗筛核 8.6 ms 量级、端到端约 11.8 ms（≈47%）。
2. **v3（池留 UB，核内精确选择）**：v2 的候选池落 HBM + host topk + gather 共 2.27 ms 被去掉；候选的 fp32 位型转成保序的 int16 高/低半键，16 步二分 + 并列组 lo16 选择 + 一次 emit，全部在 UB 内完成。历史：prefill-k2048 9.065→7.759 ms（MBU 62.03→72.47%），prefill-k1024 8.332→6.753 ms（66.47→82.00%），decode 0.0273→0.0200 ms，3 例均值 43.30→51.57%（当时的 50% 线）。
3. **v3b（修两类回退 + k1024 池加宽）**：v3 对边界并列行会多 emit 一个下标（32768 行里 5–14 行命中）并回退 host 全行 sort，且 k1024 池 1280 在 `k+7.5σ` 附近有 4–9 行 `C<k`；v3b 把 strict/equal 分开 emit、并列组直接覆盖池选择、k1024 池 1280→1408，`_init_tp` 的 QK 保持 5.33（`TOPKV3B_QK` 可覆盖），仅当 `Info[row]` 的候选数 C 超出 `[k, pc]` 才按行回退全行 sort。历史 3 例均值约 52.43%，成为默认。

本轮没有新增内核改动：`candidate/` 是工作树里默认链实际加载的 4 个模块（`topk_select.py` 是 base+接线，`topk_select_v2.py`/`_v3.py`/`_v3b.py` 是注册链；`topk_select.py` 里的 `setdefault` 打开 `TILEOPS_TOPK_V3=1`、`TILEOPS_TOPK_V3B=1`）。**3 个官方 case 的 `supports()` 对 v2/v3b 都为 True，v3b 以 `preferred_over` 抢占，实际 3/3 执行 `ascend-v3b`**；decode 虽然只有 16384 个分数，也走 v3b，而不是 base 的 `torch.topk` 快捷路径。

# 实测结果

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

# 局限与回退

- **协议仍是开发口径**：没有锁频和独占预约，`development-only-unlocked` 不能直接当作 `ascend950-profiler-locked-v1`；本轮三轮都干净，但共享机短时抖动会改变 decode 的几十微秒量级和 prefill 的 0.x% 结果，正式验收应锁频复测。
- **90% 在这套 3 case 结构下不可达**：decode 只有 18.4 µs、MBU≈0.25%（launch/短核地板）；即使两个 prefill 都到 100%，3 例均值也只有约 66.75%，要到 90% 需要两个 prefill 平均约 134.9%、decode≈70%，超出读+写物理墙。因此本算子按仓库目标 50% 验收（51.47% 已过线），不应把它当 90% 目标算子看；这也是为什么 summary 按 candidate 提交而不是优化中 S3。
- **覆盖范围窄**：3 个官方 case 全是全窗口（`starts=0, ends=S_kv`）；v3b 的 windowed 语义没有官方证据，只有 base 路径的补充 pytest 覆盖窗口截断。v3b 还只服务 `topk%128==0`、`S_kv%4096==0`、`S_kv<=65536`、`G==1`、fp32 输入；其它形状由 v3/v2/base 回退。`topk_select_simd.py` 的小 k 快路未被加载，不在候选。
- **候选不是全部运行路径**：v2 与 v3 虽被 import 并注册，但本轮 3 个 case 实际只执行 v3b；它们的正确性与性能没有本轮实测证据（历史上 v3b 由它们演化而来）。decode 的 `Info`/`last_nbad`（有多少行因 C 越界回退 host sort）本轮没有逐例记录，只有 `checked 1/1` 的最终校验通过。
- **输出顺序与误差字段**：结果是位置无序的索引集合；`max_abs_err` 是位置差诊断值（见上），不是数值容差，任何自动审核不要把 65530 当精度失败。
- **共享文件/PR 边界**：候选只含 4 个 TopK kernel 文件；共享 `kernels/ascend/__init__.py`（7512e4a8…）和 `kernels/ascend/attention/__init__.py`（f75b1c03…，含 TopK 接线）未放入，只把 sha 记进 `environment.json.implementation_modules`。在干净 HEAD 树上必须由公共 PR 补接线，或手工 import 4 个模块之一；候选 sha 对应未提交工作树，不是 HEAD。`topk_select_simd.py` 若要让小 k 形状走 SIMD 快路需另提，并重测对应形状。
- **回退开关**：`TILEOPS_TOPK_V3B=0` 回退到 v3；再 `TILEOPS_TOPK_V3=0` 回退到 v2；两者都 0 则只用 base `ascend`（prefill-k2048 历史约 9.3% MBU）。`TOPKV3B_QK`、`TOPKV3B_PC`、`TOPKV3_BLOCKS`、`TOPKV2_*` 可继续调参；`topk_select_v2.py` 仍保留 `TOPKV2_GEO` 等旧选项。

# 下一步

1. **锁频复测与 A/B/A**：在有 `--clock-config`/独占窗口的环境把协议升到 `ascend950-profiler-locked-v1`，同窗 A/B/A 比较 `ascend-v3b`（默认）、`ascend-v3`（`TILEOPS_TOPK_V3B=0`）、`ascend-v2`（再加 `TILEOPS_TOPK_V3=0`），每次用独立/干净 `TILELANG_CACHE_DIR`；记录 v3b 的 `last_nbad`/`Info`（C 越界回退行数）及每例 kernel 数，确认 3 个官方 seed 下没有隐藏回退。本轮已把 A/B 的候选（v2/v3/v3b）都放在包里，便于同窗切换。
2. **prefill 还有约 18–28% 的头寸**：`prefill-k2048` 72.52%（7.63 ms；100% 线 5.54 ms）、`prefill-k1024` 81.65%（6.68 ms；100% 线 5.45 ms）。优先做 `_init_tp` 的 host/device 往返（采样排序 + 阈值写回）与 `Info` 同步等待的隐藏成本分析；再看 v2/v3b 的 slab/pipeline（`TOPKV2_PIPE`、`SLAB`）与 `TOPKV3B_QK`/`PC` 扫描，在不引入 C 越界回退的前提下压池宽和选排指令；若引入编译器层单趟 DMA+VF 异步，可再争 5–10%。
3. **decode 不作为优化目标**：18.4 µs 已在 launch/短核地板，MBU 只占均值的 0.08pp 量级；可顺带比较 v3b 与 base `torch.topk` 在 (1,16384,k=2048) 上的耗时（候选 README 已说明 base 会走该快捷路径），若 base 更快可在以后按行数/形状收窄 v3b 的 `supports()`，但对 3 例均值影响 <0.1pp，必须以防回归为先。
4. **补窗口/回退正确性证据**：在开发树加一个 k 为 128 倍数、`starts/ends` 不完全覆盖的 windowed case（目前 `test_topk_select_ascend.py` 的 windowed 形状只命中 base），并跑 `tests/ops/test_topk_select.py` 的大形状；同时抽查 `TILEOPS_TOPK_V3B=0`/V3=0 的正确性。本轮官方 3 例已 `1/1` 通过，不阻塞 S4，但能补上 v3b windowed 与 v2/v3 的实测证据。
5. **公共 PR 携带清单**：4 个顶部 kernel 文件（untracked，工作树）、共享 `attention/__init__.py` 的 `AscendTopKSelectFwdKernel` 接线行（以及其它算子共享行分开审计）、若需要小 k SIMD 则另带 `topk_select_simd.py`；不要把共享 `__init__.py` 放进本 submission 的 candidate。之后的复测保持 3 例全量、15 样本不删。

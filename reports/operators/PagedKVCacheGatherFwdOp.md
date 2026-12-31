# PagedKVCacheGatherFwdOp

[项目进度](../README.md) · [提交材料 e3d2338c](https://github.com/Teeeio/advanced_compiler_agent/tree/e3d2338cc166bf54c5dd1859f0c42299ea83d5a9/operators/PagedKVCacheGatherFwdOp/submission) · 2026-12-29

[![PagedKVCacheGatherFwdOp · MBU 与用例覆盖](../versions/PagedKVCacheGatherFwdOp/e3d2338cc166bf54c5dd1859f0c42299ea83d5a9.svg)](../versions/PagedKVCacheGatherFwdOp/e3d2338cc166bf54c5dd1859f0c42299ea83d5a9.svg)

**自动摘录**　本轮　3 轮全保留，r1b 与 r2 污染同为 4 个尖峰，取 r1b（6/7 case 干净） · 下一步　1) 独占/锁频窗口按 ascend950-profiler-locked-v1 复测 7 例并做…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 110.799%**，相对 90% 目标的余量为 20.799 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 7 例中，5 例的 MBU 达到 90%。最低的两例依次为 `mla-small-float16`（1.642%）、`llama-cp-unaligned-bfloat16`（60.831%）。

**下一步**　1) 独占/锁频窗口按 ascend950-profiler-locked-v1 复测 7 例并做 V3/V4 同窗 A/B/A；2) 共享 tree 补 torch_npu float8 的参考/输入保持分支（本轮本地驱动 uint8 位视图绕过，Exact 0/0 不放松）；3) 共享 kernels/ascend/__init__.py 的 V3/V4 门按 lead 要求单独 PR；4) mla-small/unaligned 已贴发射地板，不再追分，补测非连续 dst 与非 32B 对齐 row_width。

**提交说明**　默认链（V4）在 7 个官方 case 全量实测：共享 kernels/ascend/__init__.py 的 TILEOPS_PAGED_KV_CACHE_GATHER/_V3/_V4 默认 1，路由 7/7 ascend-pgcgv4；主杠杆是 TileLang UB→GM store l2_cache_ctrl 4→0（旧口径 72.21→117.08%），另有 v3 小 total rows=8/grid=ceil(total/8) 与 v4 跨 request 分段整页 copy + medium rows=16。7/7 Exact（max_abs_err=0），提交轮均值 MBU 110.7991%（1.6e12 峰值，目标 90%）；3 轮全保留，r1b 与 r2 污染同为 4 个尖峰，取 r1b（6/7 case 干净）。candidate 含 6 个 op/kernel 模块；共享 __init__.py（sha 7512e4a8…9885）未随包、sha 记 environment。

[本路线历史最佳 110.799%](https://github.com/Teeeio/advanced_compiler_agent/commit/e3d2338cc166bf54c5dd1859f0c42299ea83d5a9)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 2/2 · MBU 137.655%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-chunk-fp8-float8_e4m3fn-bfloat16` | block_table 8×256 int32 · cache 2048×64×576 float8_e4m3fn · cu_seq_lens 9 int32 · dst 131072×576 bfloat16 · out_dtype=bfloat16 · scale 1 float32 | 0 | tileops | 88.693 | 159.610% | +69.610 |
| `ds-v3-mixed-bfloat16` | block_table 6×1024 int32 · cache 6144×64×576 bfloat16 · cu_seq_lens 7 int32 · dst 129024×576 bfloat16 | 0 | tileops | 160.587 | 115.700% | +25.700 |

### 通用场景 · 性能已测 5/5 · MBU 100.057%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-cp-bfloat16` | block_table 8×512 int32 · cache 4096×16×8×128 bfloat16 · cu_seq_lens 9 int32 · dst 32768×8×128 bfloat16 · seq_starts 8 int32 | 0 | tileops | 45.007 | 186.397% | +96.397 |
| `llama-cp-unaligned-bfloat16` | block_table 2×64 int32 · cache 128×16×8×128 bfloat16 · cu_seq_lens 3 int32 · dst 1024×8×128 bfloat16 · seq_starts 2 int32 | 0 | tileops | 4.310 | 60.831% | -29.169 |
| `mla-b256-bfloat16` | block_table 256×8 int32 · cache 2048×64×576 bfloat16 · cu_seq_lens 257 int32 · dst 131072×576 bfloat16 | 0 | tileops | 129.345 | 145.927% | +55.927 |
| `mla-chunk-fp8-fp16-float8_e4m3fn-float16` | block_table 2×128 int32 · cache 256×64×576 float8_e4m3fn · cu_seq_lens 3 int32 · dst 8192×576 float16 · out_dtype=float16 · scale 1 float32 · seq_starts 2 int32 | 0 | tileops | 8.388 | 105.486% | +15.486 |
| `mla-small-float16` | block_table 2×4 int32 · cache 8×64×576 float16 · cu_seq_lens 3 int32 · dst 31×576 float16 | 0 | tileops | 2.719 | 1.642% | -88.358 |

## 提交者的分析与经验

### 优化原理

`PagedKVCacheGatherFwdOp` 按 `block_table` 把每个 request 的逻辑 cache 区间 gather 成紧凑 `dst`（FP8 cache 乘 scale 反量化到 fp16/bf16），唯一输出 `dst`。7 个官方 case 都是纯访存型：行宽 576（MLA，E=[576]）或 8×128=1024（llama），`T_q` 从 31 到 131072、batch 从 2 到 512；声明字节 = 读 cache + 写 dst。主指标 MBU，目标 ≥ 90%。

本候选是开发树 `TileOPs-ascend950` **工作树**（HEAD `2362d1e9…`，工作树有 199 个未提交改动/新增）中本算子默认链的 6 个模块（`ops/attention/paged_cache_gather.py`、`kernels/attention/paged_cache_gather.py`、`kernels/ascend/attention/paged_cache_gather{,_l2,_v3,_v4}.py`），与工作树源码逐字节相同：4 个 Ascend paged 文件是新增，`kernels/attention` 的 CallSpec（+`total` 字段）与 `ops` 的 total 传参是修改。共享 `kernels/ascend/__init__.py`（854 行，含 824 行新增门，混有 GQA/SSD/GLA 等其它算子）不随 candidate 提交，其 setdefault 让 `TILEOPS_PAGED_KV_CACHE_GATHER=1`、`_V3=1`、`_V4=1`；默认注册 4 个 key，v4 的 `preferred_over` 覆盖 base/l2/v3，**7/7 路由到 `ascend-pgcgv4`**。

默认链的两个关键设计：

1. **L2 写策略（2× 主杠杆）**。TileLang `T.copy` 的 UB→GM store 默认 `l2_cache_ctrl=4`（NOTALLOC_CLEAN，写穿不分配 L2），load 默认也是 4。把 store 改为 0（NORMAL_FIRST_VICTIM）、load 保持 4（NOTALLOC_KEEP）后，同一固定 A/B harness 的 7-case 均值从 72.21% 升到 117.08%（旧 1575.4 GB/s 分母）；两版生成码在掩码 cache-mode 常量后逐字节相同，说明 2× 完全来自写路径是否经过 L2。证据：`work/perf/ops/full/19-PagedKVCacheGatherFwdOp.md` §6、`note-about/2026-12-22-2020-PagedKVCacheGather-L2-store才是2x-上轮AB-harness失效更正-v3小total.md`（早期 A/B 结论被推翻的原因也记录在那里：kernel 首次 forward 才构建）。`ds-v3-chunk-fp8`、`ds-v3-mixed`、`llama-70b-cp`、`mla-b256` 的 MBU 因此到 115–186%，超过 100% 的部分来自输出写被 L2 吸收而声明字节按读+写计。
2. **按 `total` 分流的小/中例 tile**。gather 的发射地板随 grid 增长（空 kernel grid=1 0.57 µs、grid=8 0.71 µs、grid=56 1.54 µs）。`ops/attention/paged_cache_gather.py` 在 V3/V4 门开时把 `total=dst.shape[0]` 传进 CallSpec 后：
   - v3：`0<total≤128` 用 rows=8、grid=ceil(total/8)，并保留 base 的 load/store=0/4（小例是延迟地板主导，l4s0 反而更慢）；`mla-small-float16` 3.35→2.60 µs。
   - v4：`128<total≤2048` 且 burst 且双缓冲 UB 够时用 rows=16、blocks=min(56,ceil(tiles/2))；跨 request tile 从逐行 Table/Cu 走查改为按 request 分段、每段按 page 整段 copy。直接 kernel A/B：`mla-small-float16` 2.44–2.51→2.24–2.26 µs，`llama-cp-unaligned-bfloat16` 4.49–4.68→4.27–4.34 µs，与 v3 bitwise equal；翻默认后旧口径 7-case 114.83→115.21%（`note-about/2026-12-23-0132-…`、`…-0145-PagedKVCacheGather-v4翻默认-114.83到115.21.md`）。
   - 大例保持 rows=64/56 双缓冲/l4s0（`llama-70b-cp` 为 rows=32），fp8 为 rows=56 单缓冲。

旧口径 115.04%（1575.4 GB/s 分母，3 repeats/read-flush 的自家 bench）换算到 1.6e12 峰值约 113.3%；本轮用官方 3/15/1 GiB ProfilerTimer 实测均值 110.80%，量级一致。

### 实测结果

在 `TileOPs-ascend950`、venv-py3129、卡 4 上，用官方 `benchmarks.ascend.runner.benchmark_case`（官方 seed、官方 workload 输入、`workloads.numerics.verify`）与官方 `benchmarks.ascend.timing.ProfilerTimer`（3 warmup/15 repeats/1 GiB flush、`mean_device_busy_union_ms`、峰值 1.6e12 B/s）测量；站点 guard 只认设备 0 且无锁频配置，protocol 如实为 `development-only-unlocked`。7 例全部 `measured`，每例 1 个输出全部校验（`checked_outputs = total_outputs = 1`），`max_abs_err = 0.0`（`Exact(rtol=0, atol=0)`）。提交轮（`paged-20261226-1832-card4-r1b`）逐例：

| case | latency_ms | MBU | 判读 |
|---|---:|---:|---|
| `ds-v3-chunk-fp8-float8_e4m3fn-bfloat16` | 0.088693 | 159.6100% | rows=56 单缓冲，FP8→bf16；0 尖峰 |
| `ds-v3-mixed-bfloat16` | 0.160587 | 115.7004% | rows=64 双缓冲；**4 个样本 >1.5×中位数**（2.26/2.34/1.88/1.50×），中位数 0.127019 ms 对应 146.2% |
| `llama-70b-cp-bfloat16` | 0.045007 | 186.3968% | rows=32 双缓冲，带 starts；0 尖峰 |
| `llama-cp-unaligned-bfloat16` | 0.004310 | 60.8310% | 中等 total 路由 rows=16/blocks=32；0 尖峰 |
| `mla-b256-bfloat16` | 0.129345 | 145.9270% | rows=64 双缓冲，batch=512；0 尖峰 |
| `mla-chunk-fp8-fp16-float8_e4m3fn-float16` | 0.008388 | 105.4863% | rows=56 单缓冲，FP8→fp16；0 尖峰 |
| `mla-small-float16` | 0.002719 | 1.6421% | 小 total 路由 rows=8/blocks=4，l0s4；0 尖峰 |

7 例等权均值 **110.7991%**（目标 90%，余量 +20.80 pp）；逐例仅 `mla-small-float16` 与 `llama-cp-unaligned-bfloat16` 低于 90%，其余 5 例在 105–186%。这两个小例的均值就是被发射地板拖低的（见「局限与回退」），不删样本、不按 case 挑轮。

**轮次与噪声**（全部保留在 `work/submit/runs/`，每轮 7 例 × 15 样本，未删任何样本）：

| 轮 | 目录 | 7 例均值 MBU | >1.5×中位数尖峰 | >2×中位数 | 受影响 case 数 |
|---|---|---:|---:|---:|---:|
| r1b（提交） | `paged-20261226-1832-card4-r1b` | **110.7991%** | 4 | 2 | 1（ds-mixed） |
| r2 | `paged-20261226-1835-card4-r2` | 108.9097% | 4 | 2 | 3 |
| r3 | `paged-20261226-1839-card4-r3` | 104.7112% | 7 | 4 | 3 |

选轮规则与 Merge 样板一致：按「单样本 >1.5×本 case 中位数」的污染计数取最少；r1b 与 r2 同为 4、>2× 都是 2，r1b 的污染集中在 1 个 case（其余 6 例干净）而 r2 波及 3 个 case，且 r1b 均值更高。若取各 case 中位数估「干净窗口」均值约 115.4%，因此 110.80% 是保守值。注意 r2/r3 的噪声形态不同（r3 的 `llama-70b-cp-bfloat16` 有 3 个 2.1–2.3× 样本、`mla-b256-bfloat16` 有 3 个 1.7–2.5×），说明共享主机窗口波动是主因，不是代码退化。

**两次失败尝试与 FP8 参考 workaround**（保留在 `paged-20261226-1832-card4-r1` 与 `paged-20261226-1836-card4-r1`）：本机 torch_npu 对 `float8_e4m3fn` 的两处算子不支持，导致官方 verify 在两个 FP8 case 上报错——(a) `workloads/attention/paged_cache_gather.py::ref_program` 的 `cache.flatten(0,1)[torch.cat(slots)]` 走 aclnnIndex，报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`；(b) `workloads/numerics.py::_unchanged` 的输入保持检查用 `torch.testing.assert_close`（aclnnIsClose）同样不支持 float8。本地 `tools-paged/measure_operator.py` 只对 Paged 加了两条数值等价的局部桩：FP8 索引用 `cache.view(torch.uint8)` 位视图完成再 view 回 fp8；输入保持检查对 fp8 用 `torch.equal` 比较 uint8 位视图。容差仍为官方 `Exact(rtol=0, atol=0)`；两条桩已与原始参考移到 CPU 后的结果逐 bit 对拍（两个 FP8 case 均 `torch.equal == True`、maxdiff 0）。**开发树与共享文件均未改**，raw run 的 `environment.json.note` 有记录；正式 runner 在同一 venv 上跑 FP8 仍需同样修复。

### 局限与回退

- **协议与噪声**：无锁频、无独占预约，站点 guard 与「只用卡 4」冲突，只能记 `development-only-unlocked`；三轮均保留，提交轮 r1b 有 4 个尖峰（`ds-v3-mixed-bfloat16` 的均值 0.1606 ms vs 中位数 0.1270 ms），均值 110.80% 比干净窗口估计（约 115.4%）低约 4–5 pp。换成锁频/独占窗口后建议重测再晋级。
- **小例不可达**：`mla-small-float16`（31 行）约 2.3–2.8 µs，其中空 kernel 地板（grid=4–8 约 0.6–0.7 µs）与固定开销占主导，MBU 只有 1.6–2.0%；`llama-cp-unaligned-bfloat16`（1024 行、2 MB）约 4.3 µs/60%，已接近同窗 torch `copy_` 4.01 µs 与 tile 对齐快路径约 4.34 µs，历史记录明确要到 78% 需比 torch copy 快 15%（3.3 µs），判定不可达。7 例均值能过 90% 靠的是其余 5 个大例的 105–186%；若验收改成逐例 90%，这两个小例无法达标。
- **候选范围**：candidate 只含 6 个 op/kernel 模块。共享 `kernels/ascend/__init__.py` 的 setdefault/import（V3/V4 默认 1）是公共改动，按 lead 要求另提 PR；其 sha `7512e4a8…9885` 已记入 `environment.json.implementation_modules`。单应用 candidate 时须手工设 `TILEOPS_PAGED_KV_CACHE_GATHER=1`、`_V3=1`、`_V4=1`；不设则 `total=0`、路由回 base（旧口径约 72%）。若把 `_V3/_V4` 都置 0，也是回到 base，性能大幅回退。
- **FP8 verify 的本地桩**：两个 FP8 case 的通过依赖本地驱动的位视图 workaround，不是共享 tree 的官方修复；这不放松容差（Exact 0/0，且与 CPU 原始参考 bitwise 相等），但正式评审若在同一 venv 跑官方 runner 会复现同样的两处报错。
- **未覆盖路径**：7 个 manifest case 的 `dst` 都连续、`row_width` 都 32B 对齐，因此非连续 `dst` 的 staging+copy 回退、`row_width` 非 32B 对齐时跳过 burst 的逐元素路径未在 NPU 上验证；`out_dtype` 不匹配/无 scale 等拒绝路径由 `refusal` 处理，也未纳入 7 例。
- **回退**：默认链是 `ascend-pgcgv4`。出问题时可把 `TILEOPS_PAGED_KV_CACHE_GATHER_V4=0` 回到 v3（旧口径 114.83%），或把 V3/V4 都置 0 回到 base（旧口径约 72%）；本候选的 6 个文件与 v3/v4 是 copy-on-write 关系，base 字节码 sha `0de81830…7dc13` 全程未变。更彻底的回退是还原共享 `kernels/ascend/__init__.py` 的 V3/V4 默认门。

### 下一步

1. 拿独占/可锁频窗口，用同一驱动加 `--clock-config` 复测 7 例并把 protocol 升到 `ascend950-profiler-locked-v1`；在同窗做 V3 与 V4 的 A/B/A，确认 v4 的 +0.5 pp 均值收益与逐例 bitwise 相等。
2. 把 torch_npu 的 FP8 两处限制修到共享 tree（或等价分支）：`workloads/attention/paged_cache_gather.py::ref_program` 的 FP8 索引、`workloads/numerics.py::_unchanged` 的 float8 比较（可仿照已有的 NPU complex 分支）；修好后官方 runner 无需本地桩即可跑 7/7。
3. 按 lead 要求把共享 `kernels/ascend/__init__.py` 的 V2/V3/V4 门（默认 `_V3=_V4=1`、V2 默认 0）单独提 PR；本提交只保留 op/kernel 6 文件。
4. 若还要追分：唯一剩余方向是 batch≤2 的元数据快路径（之前估 `llama-cp-unaligned-bfloat16` 可到 67–70%，但均值收益 <1 pp 且要动二分/分段结构），以及小 total 的 rows=4/2 进一步压发射地板（已判负收益）；在锁频窗口确认前不做。
5. 补测非连续 `dst` 与非 32B 对齐 `row_width` 的 burst 回退路径，并保持 7/7 exact 与 `check.py --preview` 通过后再交 S4 正式验收。

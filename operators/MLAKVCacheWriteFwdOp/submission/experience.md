# 优化原理

`MLAKVCacheWriteFwdOp` 把每个新 token 的 `[kv_c, k_pe]` 行按 `slot_mapping` 写进 paged MLA latent cache
（`slot_mapping == -1` 跳过；`k_pe` 可在写入时按 `positions` 做 RoPE；FP8 cache 先除以 `scale` 再饱和到 E4M3FN）。
指标是 MBU（`declared_bytes*1e5/(latency*1.6e12)`，目标 90%）。当前 `scripts/stages/cases.json` 有 6 个官方 case：
2 个 prefill（16384 token、16384、37.9 MB 工作集）、1 个 decode（64 token）、1 个 kimi-k2-rope（128 token）、
1 个 `ds-v3-fp8-rope`（4096 token、FP8 cache）和 1 个 `odd-tokens-neox-fp8`（7 token、FP8 cache）。
新仓旧的 `MANIFEST.yaml` 记 `verdict=direct`、MBU 112.83%，那是旧的 4 例/代表 case 口径；旧申报不覆盖两个 FP8 小例，
也没有按现在的「6 例等权算术平均」算。

本候选的默认链（5 个文件，见 `candidate/README.md`）组合了几层已经验证过的优化：

1. **base kernel（16-bit + FP8 非对齐/未开新门时的通用路径）**。一个 block 先把这一步若干 token 的整行
   `kv_c`/`k_pe` 在 UB 里铺好，再按 slot 一次 scatter store 出去，load 不依赖 slot；行地址 32B 对齐时整行走 DMA，
   否则逐 lane。关键默认开关：写用 `store_l2_cache_ctrl=8`（`WBH_FV`，写分配进 L2、回写 HBM；编译器默认 4=NOTALLOC
   直接穿透），读用 4（流式不分配）；token 按 block 均衡切分（`TILEOPS_W4_MLA_SPLIT=balanced`），
   slot/payload 都先 stage 再成批存储（`TILEOPS_W4_MLA_STORE=both`），16-bit 每 step 64 行、FP8 32 行。
   对 prefill 的 37.9 MB in-place 工作集，写被 150 MB L2 吸收，这是两个 prefill MBU >100% 的原因。
2. **FP8 元素级 SimdVF（`mla_kv_cache_write_fp8_simd.py`，`TILEOPS_MLA_FP8_SIMD` 默认 1，由共享
   `kernels/ascend/__init__.py` 的 setdefault 打开）**。原 FP8 路径的商、clamp、E4M3FN 编码、NaN code 改写是
   多趟 element-wise SimtVF（每指令约 7.4 拍）。该文件把它们融进一趟 64-lane SimdVF，并保留 NaN 的自身编码；
   结果与原路径逐字节一致（源码注释与 2026-12-21 的检查记录均写明 bit-exact）。旧口径（read-flush、
   1575.4 GB/s 分母）下 `ds-v3-fp8-rope` 31.61→18.91 µs。
3. **FP8 硬件快除 + step 级 exact 回退（`mla_kv_cache_write_fp8_fastdiv.py`，`TILEOPS_MLA_FP8_FASTDIV`
   默认 1）**。`vdiv(precision="ftz_true")` 代替 0-ULP 三候选残差搜索；再用
   `((bits(z) + 1) & 0x7FFFC) == 0` 的每 64 lane 位判定找出 E4M3FN 舍入边界附近的商，整 step 只要有一个风险
   lane 就在同一 SimdVF 内重跑 `precision="exact"`，因此结果与 exact 版逐字节一致；partial step 只循环有效行。
   旧口径下 `ds-v3-fp8-rope` 18.9→11.3 µs、`odd-tokens-neox-fp8` 5.8→3.4 µs，6 例均值 48.30→51.10%。
4. **未启用的负结果**：开发树还有 `mla_kv_cache_write_fp8_rope2d.py`（`TILEOPS_MLA_FP8_ROPE2D` 默认 0），
   尝试把每 token 一次 256 B 的 cos/sin gather 改成先 stage positions 再 2D run DMA；源码 docstring 记录
   旧口径下比现有 gather 更慢，且即便位置读免费也只能把 6 例均值抬到约 51.6%，所以仍默认关闭，不入 candidate。

本轮用新协议（官方 3/15/1 GiB ProfilerTimer、peak 1.6e12、开发态未锁频）测得的 6 例等权均值为
**58.0355%**，低于 90% 的 S4 门线，因此按任务约定交 **S3 optimization**。与旧口径 51.10% 的差异主要来自
协议（官方 1 GiB flush、15 repeats、1.6e12 分母）和 case 集合；不能直接跨口径比较。

# 实测结果

环境：`TileOPs-ascend950`（HEAD `2362d1e9…`）工作树、venv-py3129、Python 3.12.9、torch 2.13.0+cpu、
torch_npu 2.13.0.rc1、tilelang 0.1.15、CANN/驱动 9.2.0/26.2.rc1、Ascend950PR_9579，仅用卡 5
（`ASCEND_RT_VISIBLE_DEVICES=5`）。measurement 用官方 `benchmarks.ascend.runner.benchmark_case`
（官方 seed/workload 输入、`workloads.numerics.verify`）和官方 `benchmarks.ascend.timing.ProfilerTimer`
（预 3/采 15/1 GiB flush、`mean_device_busy_union_ms`）。站点 guard 只认设备 0 且本机无锁频配置，所以
protocol 如实写 `development-only-unlocked`，没有借 locked 协议。6 例全部 `measured`，每例一个输出
`kv_cache` 全部校验（`checked_outputs = total_outputs = 1`），`max_abs_err = 0.0`。

提交轮 `mlakv-20261227-1521-card5-r2` 逐例：

| case | latency_ms | MBU | 判读 |
|---|---:|---:|---|
| `ds-v3-decode-bfloat16-bfloat16` | 0.002423 | 3.8161% | 64 token、148 KB；2.42 µs 基本是发射/固定开销 |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 0.018556 | 24.9434% | 4096 token、FP8 cache、4096 次 cos/sin 256 B gather；simd+fastdiv 路径 |
| `ds-v3-prefill-bfloat16-bfloat16` | 0.015096 | 156.8330% | 16384 token、37.9 MB；写被 L2 吸收 |
| `ds-v3-prefill-float16-float16` | 0.015084 | 156.9515% | 同上，fp16 |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 0.003646 | 5.3711% | 128 token、313 KB；带 interleaved RoPE |
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | 0.002670 | 0.2978% | 7 token、12.7 KB；发射地板，simd+fastdiv 路径 |

6 例等权均值 **58.0355%**，只有两个 prefill（≥156%）达到 90%，其余 4 例低于 90%；按 S3 口径提交。

**三轮与噪声**（全部保留在 `work/submit/runs/`，每轮 6 例 × 15 样本，没有删任何样本或挑 case）：

| 轮 | 目录 | 6 例均值 MBU | >1.5×中位数样本 | >2×中位数样本 |
|---|---|---:|---:|---:|
| r1 | `mlakv-20261227-1519-card5-r1` | 57.8785% | 0 | 0 |
| **r2（提交）** | `mlakv-20261227-1521-card5-r2` | **58.0355%** | **0** | **0** |
| r3 | `mlakv-20261227-1523-card5-r3` | 48.3385% | 7 | 5 |

r3 的污染集中但不止一处：`ds-v3-prefill-bfloat16-bfloat16` 3 个尖峰（均值 0.019140 ms vs 中位数 0.015502，
MBU 123.69%）、`ds-v3-prefill-float16-float16` 2 个（132.51% vs 中位数对应 156% 左右）、
`kimi-k2-rope-bfloat16-bfloat16-bfloat16` 2 个（4.96%）。r1/r2 都是 0 尖峰，r2 均值比 r1 高 0.16 pp，
按「污染最少、再取均值更高」选 r2；r1/r3 原样保留，未被删除。r1 与 r2 的逐例差异都在 ±2% 内
（例如 fp8-rope 18.448 vs 18.556 µs），说明 57.9–58.0% 是当前默认链在这台共享主机上的稳定水平。

**FP8 参考在本机的三处 torch_npu 限制与 workaround**（只改本地 `tools-mlakv/measure_operator.py`，
未改开发树/共享文件）：

1. `workloads/attention/mla_cache_write.py::ref_program` 的 FP8 scatter 走 aclnnIndexPutImpl，报
   `Tensor self not implemented for DT_FLOAT8_E4M3FN`；
2. 同一 workload 的 `verification`（旋转区间 Custom）里 `flat_got[rows, latent:]` 走 aclnnIndex，同样报错；
3. `workloads/numerics.py::_unchanged` 的输入保持检查用 `torch.testing.assert_close`（aclnnIsClose）比较
   fp8 cache 也报错。

三条都用 `view(torch.uint8)` 位移视图保持逐 bit 相同语义：scatter 用 uint8 位视图赋值、旋转校验取出同一批行后
`view(float8_e4m3fn).double()`、输入保持用 `torch.equal` 比较 uint8 位视图；容差策略不变，6/6
`max_abs_err = 0.0`。最初只补了前两条，单例探针 `mlakv-probe-odd-fp8-card5` 在 `_unchanged`
的 aclnnIsClose 上失败，补第三条后 `mlakv-probe2-odd-fp8-card5` 通过（两个目录都保留）。新仓已提交公共修复
PR #51（状态以新仓为准）；在该修复或等价改动落到共享 tree 之前，正式 runner 在同一个 venv 跑这两个 FP8
case 仍会复现这三处报错。

补充正确性：在同一个 venv、卡 5 上先 `import tileops.ascend` 再
`pytest tests/ops/test_mla_kv_cache_write_ascend.py -q --tileops-device npu`，**9 passed in 72.18s**
（log `work/submit/logs/mlakv-pytest-card5.log`；该文件用 CPU 参考覆盖 FP8，不依赖上面的 NPU workaround）。
候选 5 个文件的 sha 与 `environment.json.implementation_modules` 中的对应模块一致，`source_changed=false`。

# 局限与回退

- **S4 不成立的原因（结构性）**。三个小例的 90% 目标延迟分别是 `ds-v3-decode-…` 0.103 µs、
  `kimi-k2-rope-…` 0.218 µs、`odd-tokens-neox-fp8-…` 0.0088 µs，都低于本机空 kernel 的发射地板
  （历史探针 grid=1 约 0.57 µs、grid=56 约 1.54 µs），物理上不可能达 90%。即使两个 prefill 都跑到按
  declared_bytes 估算的读带宽上界（约 199% MBU），在三小例维持现状时还需要
  `ds-v3-fp8-rope-…` 到约 132% 才能把 6 例均值推到 90%，而它现在只有 24.94%。所以本算子在当前 case
  构成下只能按 S3 交；若验收要求逐算子 S4，需要先改 case 集合/门槛或明确豁免小例，而不是再调 kernel。
- **小工作集不可达**：`ds-v3-decode-…`（64 token/148 KB）2.42 µs、`kimi-k2-rope-…`（128 token/313 KB）
  3.65 µs、`odd-tokens-neox-fp8-…`（7 token/12.7 KB）2.67 µs，发射与固定 DMA 开销主导；这三个 case 的
  主要意义是校验多 dtype/多布局，不是带宽测量。
- **FP8-rope 的剩余成本**：4096 token 每个一次 256 B cos/sin gather 仍是主要开销；simd 已把元素级两趟
  SimtVF 合成一趟 SimdVF，fastdiv 已把 0-ULP 除法换成「硬件除法 + step 级 exact 回退」且逐字节一致。
  rope2d（2D run gather）在本轮未开启，源码记录旧口径为负收益；在当前官方协议下没有重测，不能宣称它
  能改善 58.04% 的均值。
- **协议与窗口噪声**：无锁频、无独占预约、共享主机；r3 出现 7 个尖峰，把均值拉到 48.34%，说明无锁频
  窗口的轮间波动真实存在。提交轮 r2 虽为 0 尖峰，仍建议在锁频/独占窗口复测后再评审。
- **回退**：`TILEOPS_MLA_FP8_FASTDIV=0` 回到 SimdVF exact 除法（`ascend-mla-fp8-simd`，旧口径
  `ds-v3-fp8-rope` 18.9 µs）；再把 `TILEOPS_MLA_FP8_SIMD=0` 则回到 base 的 SimtVF FP8 路径（旧口径
  6 例均值 46.66%，本轮未重测）。两个 prefill 的 L2 写收益来自 base 的 `TILEOPS_W4_MLA_STORE_L2=8`；
  设 0 会回到默认 NOTALLOC，历史口径下明显回退。`TILEOPS_MLA_FP8_ROPE2D` 保持 0。
- **候选边界**：共享 `kernels/ascend/__init__.py` 的 `TILEOPS_MLA_FP8_SIMD/FASTDIV` 两层 setdefault 与
  import 不随 candidate 提交；单应用 candidate 时要手工 export 并 import 三个 Ascend 模块，否则两个 FP8
  case 会落到 base 路径。
- **FP8 verify 的本地桩**：6/6 的通过依赖本地驱动的三条位视图 workaround；容差没有放松，但与 CPU 原始
  参考的逐 bit 对拍尚未在正式 runner 上复现（公共 PR #51 落地后再跑官方 runner 复核）。
- **未覆盖路径**：官方 6 例没有 `slot_mapping=-1`、`latent_dim`/`rope_dim` 非 64 倍数的 FP8 调用、非 32B
  对齐行宽的 scatter 回退；这些路径由测试文件和 base `refusal` 覆盖，但不在本协议 6 例里。

# 下一步

1. 拿可锁频/独占窗口，用同一驱动复测 6 例并把 protocol 升到 `ascend950-profiler-locked-v1`；在同窗做
   `TILEOPS_MLA_FP8_FASTDIV=1/0`、`TILEOPS_MLA_FP8_SIMD=1/0` 的 A/B/A，量化这两个默认门在官方 1 GiB
   flush 口径下的真实收益（旧口径的数据不能直接外推）。
2. 把公共修复 PR #51（FP8 参考的 aclnnIndexPutImpl / aclnnIndex / aclnnIsClose 三处）推进合入；合入后用官方
   runner 重跑 6/6，确认不需要本地 workaround，并把该验证写入 experience。
3. 按 lead 要求单独提共享 `kernels/ascend/__init__.py` 的 `TILEOPS_MLA_FP8_SIMD=1`、
   `TILEOPS_MLA_FP8_FASTDIV=1` 门（以及仓库现有的其它算子的门）为公共改动；本提交只保留 5 个 op/kernel
   文件与说明。
4. 若评审要求继续追分，唯一有现实空间的是 `ds-v3-fp8-rope-…`：在已有两次负结果（position 预取崩溃、
   rope2d 更慢）之后，需要重新设计 cos/sin 的批量 gather（例如按 block 预取整段 table 到 UB 再做向量化
   索引）并先在官方协议下 A/B；三个小例的发射地板不可优化，两个 prefill 已到读带宽上界的约 79%
   （15.1 µs vs 约 11.9 µs 读下限）。
5. 补一个 `TILEOPS_MLA_FP8_SIMD=0` 与 `TILEOPS_MLA_FP8_FASTDIV=0` 的回归/性能对照（9 个 pytest case
   在默认门下已通过；轮询两个门的组合可以确认回退路径同样正确）。

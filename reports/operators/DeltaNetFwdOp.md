# DeltaNetFwdOp

[项目进度](../README.md) · [提交材料 d87e5e65](https://github.com/Teeeio/advanced_compiler_agent/tree/d87e5e657e1caa864986207a3cc212c4a7a812e6/operators/DeltaNetFwdOp/submission) · 2026-12-30

[![DeltaNetFwdOp · MBU 与用例覆盖](../versions/DeltaNetFwdOp/d87e5e657e1caa864986207a3cc212c4a7a812e6.svg)](../versions/DeltaNetFwdOp/d87e5e657e1caa864986207a3cc212c4a7a812e6.svg)

**自动摘录**　本轮　两种 16K 分块方案均退化，保留原实现 · 瓶颈　预填充 12 例平均 MBU 14.597%，全融合增加递推依赖

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangsicheng · AscendNPU-IR

**本轮验证**　共 18 例，正确性通过 18 例。

**平均 MBU 37.094%**，距 90% 目标还差 52.906 个百分点。

已测 18 例中，4 例的 MBU 达到 90%。最低的两例依次为 `prefill-l2norm-ragged-bfloat16`（8.206%）、`prefill-2k-bfloat16`（10.531%）。

**当前阻塞**　距目标差 52.906 个百分点。预填充 12 例平均 MBU 14.597%，全融合增加递推依赖。FLA 16 行参考配置待确认。

**下一步**　确认预填充参考分块口径。后续在 OpenTileIR 保留 W/U 并行准备，先对照只在扫描内计算 Att 的 16K 版本。

**提交说明**　交接版 950PR 开发实测 18/18 双输出通过，平均 MBU 37.094%。两种 16K 分块方案均退化，保留原实现。

[本路线历史最佳 37.094%](https://github.com/Teeeio/advanced_compiler_agent/commit/d87e5e657e1caa864986207a3cc212c4a7a812e6)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 18/18 · MBU 37.094%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-continued-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | 7.629e-06 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 22.485 | 93.998% | +3.998 |
| `decode-continued-float16` | beta 8×1×32 float16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 float16 · o 8×1×32×128 float16 · q 8×1×32×128 float16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 float16 | 9.537e-07 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 22.418 | 94.280% | +4.280 |
| `decode-fresh-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | 2.384e-07 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 11.372 | 93.651% | +3.651 |
| `decode-l2norm-bfloat16` | beta 4×1×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×1×16×128 bfloat16 · o 4×1×16×128 bfloat16 · q 4×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×1×16×128 bfloat16 | 0.0001044 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 7.296 | 72.425% | -17.575 |
| `decode-narrow-b17-bfloat16` | beta 17×1×6 bfloat16 · final_state 17×6×64×64 float32 · initial_state 17×6×64×64 float32 · k 17×1×6×64 bfloat16 · o 17×1×6×64 bfloat16 · q 17×1×6×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 17×1×6×64 bfloat16 | 4.768e-07 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 4.776 | 44.421% | -45.579 |
| `deltanet-1.3b-cont-b4-bfloat16` | beta 4×257×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×257×16×128 bfloat16 · o 4×257×16×128 bfloat16 · q 4×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×257×16×128 bfloat16 | 0.0008141 | ['AscendDeltaNetDensePrefillFwdKernel'] | 87.125 | 18.124% | -71.876 |
| `deltanet-1.3b-continue-bfloat16` | beta 1×257×16 bfloat16 · final_state 1×16×128×128 float32 · initial_state 1×16×128×128 float32 · k 1×257×16×128 bfloat16 · o 1×257×16×128 bfloat16 · q 1×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×257×16×128 bfloat16 | 0.0007876 | ['AscendDeltaNetDensePrefillFwdKernel'] | 29.126 | 13.553% | -76.447 |
| `deltanet-1.3b-decode-b32-bfloat16` | beta 32×1×16 bfloat16 · final_state 32×16×128×128 float32 · initial_state 32×16×128×128 float32 · k 32×1×16×128 bfloat16 · o 32×1×16×128 bfloat16 · q 32×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 32×1×16×128 bfloat16 | 0.0001301 | ['AscendDeltaNetDenseDecodeFwdKernel'] | 45.085 | 93.760% | +3.760 |
| `prefill-12k-continued-bfloat16` | beta 2×12288×4 bfloat16 · final_state 2×4×64×64 float32 · initial_state 2×4×64×64 float32 · k 2×12288×4×64 bfloat16 · o 2×12288×4×64 bfloat16 · q 2×12288×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×12288×4×64 bfloat16 | 0.0007777 | ['AscendDeltaNetDensePrefillFwdKernel'] | 271.556 | 11.690% | -78.310 |
| `prefill-16k-bfloat16` | beta 2×16384×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×16384×4×64 bfloat16 | 0.0007278 | ['AscendDeltaNetDensePrefillFwdKernel'] | 358.561 | 11.766% | -78.234 |
| `prefill-2k-bfloat16` | beta 2×2048×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×2048×4×64 bfloat16 | 0.0007734 | ['AscendDeltaNetDensePrefillFwdKernel'] | 50.760 | 10.531% | -79.469 |
| `prefill-3000-bfloat16` | beta 2×3000×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×3000×4×64 bfloat16 · o 2×3000×4×64 bfloat16 · q 2×3000×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×3000×4×64 bfloat16 | 0.0007542 | ['AscendDeltaNetDensePrefillFwdKernel'] | 73.550 | 10.594% | -79.406 |
| `prefill-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | 0.001015 | ['AscendDeltaNetDensePrefillFwdKernel'] | 195.185 | 21.867% | -68.133 |
| `prefill-8k-bfloat16` | beta 2×8192×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×8192×4×64 bfloat16 | 0.0008332 | ['AscendDeltaNetDensePrefillFwdKernel'] | 183.725 | 11.504% | -78.496 |
| `prefill-l2norm-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×4096×16×128 bfloat16 | 0.0009408 | ['AscendDeltaNetDensePrefillFwdKernel'] | 235.034 | 18.159% | -71.841 |
| `prefill-l2norm-ragged-bfloat16` | beta 1×3000×6 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×6×64×64 float32 · k 1×3000×6×64 bfloat16 · o 1×3000×6×64 bfloat16 · q 1×3000×6×64 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×3000×6×64 bfloat16 | 0.0009387 | ['AscendDeltaNetDensePrefillFwdKernel'] | 73.461 | 8.206% | -81.794 |
| `varlen-4x1k-bfloat16` | beta 1×4096×4 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×4×64×64 float32 · k 1×4096×4×64 bfloat16 · o 1×4096×4×64 bfloat16 · q 1×4096×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×4×64 bfloat16 | 0.0007551 | ['AscendDeltaNetDensePrefillFwdKernel'] | 41.161 | 13.186% | -76.814 |
| `varlen-ragged-bfloat16` | beta 1×4096×16 bfloat16 · cu_seqlens 5 int64 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | 0.001045 | ['AscendDeltaNetDensePrefillFwdKernel'] | 181.936 | 25.981% | -64.019 |

## 提交者的分析与经验

### DeltaNetFwdOp · 950PR 开发复测与预填充瓶颈

### 优化原理

保留原交接实现。解码与预填充分开调度，扫描状态驻留 UB。预填充先并行准备分块变换矩阵 W、U 和注意力矩阵 Att，然后按顺序更新状态。在 16K 用例上，准备平均耗时 160.707 µs，扫描平均耗时 197.853 µs。两次试验分别尝试缩短求解和省去中间矩阵的全局读写。

### 实测结果

2026-12-30 的独立开发测量使用 #65 源码。18 例均核对主输出和末状态，回放 270 个 FFTS 窗口。逐例输入、种子、双指标和计时原值见[实测记录](results.jsonl)。

|范围|验证并计时|平均 MBU|对整项差距的贡献|
|---|---:|---:|---:|
|解码|6/6|82.089%|2.637 个百分点|
|预填充|12/12|14.597%|50.269 个百分点|
|合计|18/18|37.094%|52.906 个百分点|

各组差距按（90% − 组均值）× 组用例数 / 18 计算。预填充占净差距约 95%。解码维持当前成绩时，预填充平均要达到 93.96%。最低项是 `prefill-l2norm-ragged-bfloat16`，MBU 8.206%。四个常规长序列用例即使均到 90%，其余不变，整项也仅约 54.57%。

### 两轮单例初筛

两轮各提交三个候选，按预估整项收益除以卡秒排序，每轮只测第一名。共同用例为 `prefill-16k-bfloat16`，形状 [2, 16384, 4, 64]，均通过双输出开发校验。每版 15 窗，按同一设备标识、工具链与参考配置对照。仅交接版进入全量记录。

|版本|均时 µs|中位数 µs|单例 MBU|相对基线耗时|
|---|---:|---:|---:|---:|
|交接版|358.561|358.125|11.766%|基线|
|pair32|371.263|371.456|11.364%|+3.54%|
|shard36|1488.232|1488.027|2.835%|+315.06%|

- **pair32** 把 64 行求解拆成两个 32 行对角块，用矩阵乘法连接。准备阶段增加 9.855 µs，扫描增加 2.848 µs，未观察到净收益。
- **shard36** 按值列分片，直接前代求残差。回收的生成代码没有 W、U、Att 全局指针，15 窗均命中融合核。三份矩阵各 16 MiB，读写各一次为 96 MiB，计入 W 和 Att 的重复读取约 128 MiB。这是逻辑访问量，未测实际 HBM 流量。
- 融合把可并行准备的求解移入 16 路状态递推，每路从 256 步增至 512 步，每步依赖 32 行前代。实测各窗为 1487.383–1489.667 µs。同步和求解对退化的各自贡献尚未分离。筛选时低估了串行代价，后续估算应将每步依赖和可并行块数分别计算。

两轮的均时和中位数均未低于 351.389 µs 的晋级线，未再测反向对照和全量。回执标识分别为 `delta20261230120613` 和 `delta20261230123449`。两项失败试验均未替换计分代码。

### 旧仓历史索引

下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/DeltaNetFwdOp/perf/perf_records.jsonl)，旧版 18 条记录的 MBU 均值为 36.8644%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `decode-continued-bfloat16` | 23.3060 | 90.6864 | 同名待核 |
| `decode-continued-float16` | 22.6990 | 93.1142 | 同名待核 |
| `decode-fresh-bfloat16` | 11.3870 | 93.5248 | 同名待核 |
| `decode-l2norm-bfloat16` | 7.1230 | 74.1853 | 同名待核 |
| `decode-narrow-b17-bfloat16` | 4.8770 | 43.5030 | 同名待核 |
| `deltanet-1.3b-cont-b4-bfloat16` | 87.2400 | 18.0997 | 同名待核 |
| `deltanet-1.3b-continue-bfloat16` | 29.1220 | 13.5552 | 同名待核 |
| `deltanet-1.3b-decode-b32-bfloat16` | 44.9300 | 94.0835 | 同名待核 |
| `prefill-12k-continued-bfloat16` | 272.1030 | 11.6662 | 同名待核 |
| `prefill-16k-bfloat16` | 359.7600 | 11.7269 | 同名待核 |
| `prefill-2k-bfloat16` | 53.5200 | 9.9874 | 同名待核 |
| `prefill-3000-bfloat16` | 73.7440 | 10.5661 | 同名待核 |
| `prefill-4k-bfloat16` | 195.2800 | 21.8560 | 同名待核 |
| `prefill-8k-bfloat16` | 184.5190 | 11.4543 | 同名待核 |
| `prefill-l2norm-4k-bfloat16` | 234.9250 | 18.1676 | 同名待核 |
| `prefill-l2norm-ragged-bfloat16` | 73.1220 | 8.2442 | 同名待核 |
| `varlen-4x1k-bfloat16` | 41.8280 | 12.9752 | 同名待核 |
| `varlen-ragged-bfloat16` | 180.6710 | 26.1624 | 同名待核 |

### 局限与回退

旧记录写的是入口 deltanet_fwd.py，所记摘要实际对应 _deltanet_chunked.py。第 4 轮和早期汇总分开保留。本轮已分别核对两份加载源码的摘要，未把历史均值差异计作优化收益。

原 FLA 参考的 64 阶合并路径曾报 UB 未对齐。仅对隔离环境的 NPU 预填充指定 16 行分块，解码不变。另一批 12 例预填充通过 CPU 递推交叉检查，不能替代同输入 GPU 对照。设备内存查询曾回退到 aclrtGetMemInfo，FLA 用 64 KiB 估计 UB。运行条件、参考配置和正式验收缺口见[复现说明](candidate/README.md)。本次仅登记 S3 开发实测。

### 下一步

先确认参考配置。转入 OpenTileIR 后单独建立基线，保留 W/U 并行准备，只在扫描内重建 Att。优先验证 16K 及变长归一化用例。跨路线不沿用本轮成绩。

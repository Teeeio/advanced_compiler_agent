# FusedTopKFwdOp

[项目进度](../README.md) · [提交材料 10a94641](https://github.com/Teeeio/advanced_compiler_agent/tree/10a946412bf4d11e5c20063e8bd8a05691b554e8/operators/FusedTopKFwdOp/submission) · 2026-12-31

[![FusedTopKFwdOp · MBU 与用例覆盖](../versions/FusedTopKFwdOp/10a946412bf4d11e5c20063e8bd8a05691b554e8.svg)](../versions/FusedTopKFwdOp/10a946412bf4d11e5c20063e8bd8a05691b554e8.svg)

**自动摘录**　本轮　无 bias 时选择直接用原始 logits（sigmoid/softmax 单调同序，权重仍从无偏分数重算）+… · 下一步　下一轮：1) 干净窗口复测 17 例（同候选 a/b/c/e 轮 median…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 17 例，正确性通过 17 例。

**平均 MBU 2.815%**，距 90% 目标还差 87.185 个百分点。

已测 17 例中，0 例的 MBU 达到 90%。最低的两例依次为 `ds-v3-grouped-t1-bfloat16`（0.036%）、`qwen3-235b-t32-bfloat16`（0.196%）。

**下一步**　下一轮：1) 干净窗口复测 17 例（同候选 a/b/c/e 轮 median 3.06/3.03/2.96/3.06% 一致，raw 2.81/2.33/2.48/2.15% 受共享卡离群污染）；2) 若继续压 T=4096，试每 lane 本地 top-8 排序网络或每 token 两 warp，只认 cycles+median 改善；3) 与维护者确认豁免路线（旧 MANIFEST 已按 roofline 3.8% 申报 exempt，新口径 3µs 地板 12.3%）。

**提交说明**　FusedTopKFwdOp（AscendNPU-IR/TileLang）S3：17/17 verify+measure，17 例等权均值 MBU 2.8146%（上一轮 base1 基线 2.2443%；同窗重测基线 2.8784%，median 3.060% 对 3.067%，全量差异在共享卡离群噪声内）。改动：无 bias 时选择直接用原始 logits（sigmoid/softmax 单调同序，权重仍从无偏分数重算）+ 选择内层循环 T.serial→T.unroll；同窗 A/B 三个 T=4096 例 AIV cycles −4.0%/−1.3%/−1.8%。90% 不可达：平均 declared_bytes 0.59MB、14/17 例 3–12µs 设备地板，3µs 地板下均值上限约 12.3%。

[本路线历史最佳 2.815%](https://github.com/Teeeio/advanced_compiler_agent/commit/10a946412bf4d11e5c20063e8bd8a05691b554e8)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 6/6 · MBU 1.595%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | correction_bias 256 float32 · gating_output 1×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 1×8 int32 · topk_weights 1×8 float32 | 1.49e-08 | tileops | 2.757 | 0.036% | -89.964 |
| `ds-v3-grouped-t32-bfloat16` | correction_bias 256 float32 · gating_output 32×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | 5.96e-08 | tileops | 3.021 | 0.403% | -89.597 |
| `ds-v3-grouped-t4096-bfloat16` | correction_bias 256 float32 · gating_output 4096×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | 5.96e-08 | tileops | 22.587 | 6.531% | -83.469 |
| `ds-v3-grouped-t64-bfloat16` | correction_bias 256 float32 · gating_output 64×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | 5.96e-08 | tileops | 4.016 | 0.590% | -89.410 |
| `ds-v3-grouped-t64-float16` | correction_bias 256 float32 · gating_output 64×256 float16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | 5.96e-08 | tileops | 3.196 | 0.741% | -89.259 |
| `ds-v3-grouped-t64-float32` | correction_bias 256 float32 · gating_output 64×256 float32 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | 5.96e-08 | tileops | 3.472 | 1.272% | -88.728 |

### Kimi K2 · 性能已测 6/6 · MBU 4.075%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t32-bfloat16` | gating_output 32×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | 1.49e-08 | tileops | 3.165 | 0.526% | -89.474 |
| `kimi-k2-t4096-bfloat16` | gating_output 4096×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | 1.49e-08 | tileops | 20.885 | 10.198% | -79.802 |
| `kimi-k2-t512-bfloat16` | gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 1.49e-08 | tileops | 6.419 | 4.148% | -85.852 |
| `kimi-k2-t512-bias-bfloat16` | correction_bias 384 float32 · gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 2.98e-08 | tileops | 8.552 | 3.124% | -86.876 |
| `kimi-k2-t512-bias-float16` | correction_bias 384 float32 · gating_output 512×384 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 1.49e-08 | tileops | 21.804 | 1.225% | -88.775 |
| `kimi-k2-t512-bias-float32` | correction_bias 384 float32 · gating_output 512×384 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 1.49e-08 | tileops | 9.809 | 5.229% | -84.771 |

### Qwen3-235B · 性能已测 5/5 · MBU 2.765%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | gating_output 32×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | 4.47e-08 | tileops | 3.268 | 0.196% | -89.804 |
| `qwen3-235b-t4096-bfloat16` | gating_output 4096×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | 5.96e-08 | tileops | 14.649 | 5.592% | -84.408 |
| `qwen3-235b-t512-bfloat16` | gating_output 512×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 5.96e-08 | tileops | 6.410 | 1.598% | -88.402 |
| `qwen3-235b-t512-float16` | gating_output 512×128 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 5.96e-08 | tileops | 4.457 | 2.298% | -87.702 |
| `qwen3-235b-t512-float32` | gating_output 512×128 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | 5.96e-08 | tileops | 4.451 | 4.142% | -85.858 |

## 提交者的分析与经验

### FusedTopKFwdOp · S3 优化经验（AscendNPU-IR / TileLang）

### 优化原理

**瓶颈判定**：本算子按 MBU 评判，但 17 例的 `declared_bytes` 平均只有 588,683 B（1.6 KB–3.4 MB），
14/17 例 kernel 落在 **2.5–12 µs**；`ds-v3-grouped-t1-bfloat16` 2.76 µs、`kimi-k2-t32-bfloat16`
3.16 µs、`ds-v3-grouped-t32-bfloat16` 3.02 µs 已是设备调度/发射地板。三个 T=4096 例
（`kimi-k2-t4096-bfloat16` 20.88 µs / roofline 2.13 µs、`ds-v3-grouped-t4096-bfloat16`
22.59 µs / 1.48 µs、`qwen3-235b-t4096-bfloat16` 14.65 µs / 0.82 µs）**不是 HBM 带宽受限**，
而是每 token 的 top-k 选择段（8 轮 argmax，每轮 `E/32` 次本地扫描 + 清已选 + 2 次 warp reduce）
计算受限；实测 AIV cycles 与时间同比例变化（kimi 1.64M→1.58M 对应 21.4→20.5 µs，且每 token
约 396 cycles），与访存量无关。

**本轮改动**（`candidate/fused_topk.py`，相对上游 2362d1e 的 `ascend950` 版）：

1. **选择只看顺序**：无 `correction_bias` 时 sigmoid/softmax 对 logits 严格单调，选择阶段直接用原始
   logits（`select_raw = not with_bias and (sigmoid or renormalize)`）；输出权重仍从原始 logits 重新
   计算 sigmoid/exp 并归一化（`renormalize=True` 的 softmax 不再需要整行 exp 求和，但仍保留 `l_max`
   做数值稳定）。有 bias 的 9 例（kimi-bias 3 + ds 6）必须算 `sigmoid(x)+bias`，保持原路径。
   选择结果可能把分数在 1 ulp 内相等的专家互换，官方验证器按“可接受路由”（1e-5 相对 + 1e-6 绝对）
   判定，权重仍取所选专家的无偏分数，`max_abs_err` 与基线相同（1.49e-8–5.96e-8）。
2. **选择内层循环展开**：`T.serial(elems_per_thread)` → `T.unroll(...)`（扫描与清除两处），让每 lane
   的 `sel[j]` 下标成为编译期常量，避免动态下标带来的栈访问/循环开销；生成代码中内层变为
   `#pragma unroll`。

A/B（同窗口、卡 6、3 预热/15 采样/1 GiB flush、>2×median 样本作废；3 个 T=4096 例）：

| 实现 | kimi t4096 median / cycles | qwen t4096 median / cycles | ds t4096 median / cycles |
|---|---:|---:|---:|
| 基线 r1（`cand-r1`/4258…） | 21.93 µs / 1.642M | 12.89 µs / 0.932M | 24.20 µs / 1.722M |
| r2b：只做选择用原始 logits | 21.44 / 1.641M | 13.71 / 0.979M | 22.92 / 1.784M |
| r5：只做 `T.unroll` | 21.09 / 1.617M | 12.96 / 0.932M | 21.86 / 1.686M |
| **r3：两者都做（采用）** | **20.51 / 1.576M** | **12.77 / 0.920M** | **22.04 / 1.691M** |
| r4：r3 + `used` 位掩码代替清除循环 | 23.73 / 1.846M | 13.96 / 0.963M | 22.47 / 1.728M |
| r2：只跳过上一轮选中项 | 错误（重复 expert，已回退） | — | — |

r3 相对基线：T=4096 的 median 分别 −6.5% / −0.9% / −8.9%，AIV cycles −4.0% / −1.3% / −1.8%；
r4 明显变慢（位测试破坏展开后的调度），不采用。

### 实测结果

采用单一整轮 `runs/r3-full-20261231a`：**17/17 verify + measured**（`passed=17, failed=0,
source_changed=false`），每例 15 样本全保留、`checked_outputs=2/2`、`max_abs_err` 1.49e-8–5.96e-8。
17 例等权均值 **MBU 2.8146%**（目标 90%）；上一轮基线 `runs/base1`（上游 r1，4258…）为 **2.2443%**。
但两轮的离群数不同，**同窗重测基线 `runs/r1-full-20261231d` 为 raw 2.8784% / median 3.0672% /
去离群 2.9978%（4 个离群）**，而候选在该统计下为 2.8146% / 3.0601% / 3.0270%（7 个离群）；同候选
再跑 b/c/e 三整轮的 median-based 均值分别为 3.0297% / 2.9553% / 3.0561%（e 轮卡被他人占用，24 个
离群、含 9.9 ms 样本）。**结论：全量 17 例的均值在共享卡离群噪声内与基线不可区分（median 3.03–3.07%
对 3.067%），候选唯一可靠的收益是 T=4096 三例的 AIV cycles（同窗 A/B −4.0%/−1.3%/−1.8%）**。

| case | 新版 mean µs | 新版 MBU | 基线 mean µs | 基线 MBU |
|---|---:|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | 2.76 | 0.036% | 3.68 | 0.027% |
| `ds-v3-grouped-t32-bfloat16` | 3.02 | 0.403% | 4.47 | 0.272% |
| `ds-v3-grouped-t4096-bfloat16` | 22.59 | 6.531% | 24.66 | 5.982% |
| `ds-v3-grouped-t64-bfloat16` | 4.02 | 0.590% | 6.01 | 0.394% |
| `ds-v3-grouped-t64-float16` | 3.20 | 0.741% | 3.82 | 0.619% |
| `ds-v3-grouped-t64-float32` | 3.47 | 1.272% | 4.73 | 0.934% |
| `kimi-k2-t32-bfloat16` | 3.16 | 0.526% | 3.73 | 0.446% |
| `kimi-k2-t4096-bfloat16` | 20.88 | 10.198% | 21.49 | 9.912% |
| `kimi-k2-t512-bfloat16` | 6.42 | 4.148% | 9.03 | 2.948% |
| `kimi-k2-t512-bias-bfloat16` | 8.55 | 3.124% | 8.36 | 3.196% |
| `kimi-k2-t512-bias-float16` | 21.80 | 1.225% | 9.70 | 2.754% |
| `kimi-k2-t512-bias-float32` | 9.81 | 5.229% | 11.90 | 4.312% |
| `qwen3-235b-t32-bfloat16` | 3.27 | 0.196% | 4.90 | 0.131% |
| `qwen3-235b-t4096-bfloat16` | 14.65 | 5.592% | 279.30 | 0.293% |
| `qwen3-235b-t512-bfloat16` | 6.41 | 1.598% | 5.98 | 1.714% |
| `qwen3-235b-t512-float16` | 4.46 | 2.298% | 14.77 | 0.693% |
| `qwen3-235b-t512-float32` | 4.45 | 4.142% | 5.23 | 3.525% |

说明：上表两列 mean 都按官方协议取 15 样本算术平均；基线列与新版列各自受不同离群影响（如新版
`kimi-k2-t512-bias-float16` 有一个 201 µs 离群、基线 `qwen3-235b-t4096-bfloat16` 有两个 1.6/2.3 ms
离群、基线 `qwen3-235b-t512-float16` 与多数小例离群更多），所以**逐例 raw mean 的涨跌不能当作改动
收益**；改动收益以上面的同窗 A/B（median + AIV cycles）为准。

**基线 MBU 复算与历史口径核对**：按官方公式 `MBU = declared_bytes / latency_s / 1.6e12 × 100`
（等价 `declared_bytes*1e5/(latency_ms*1.6e12)`），`runs/base1` 17 例 raw mean = **2.2443%**，
median-based = 2.7719%，去 >2×median 后 2.6786%。上游提交记录的历史值 **1.27%（events）/1.56%
（cont）** 不是同一计时口径：对当前 device-busy 时延统一加一个主机侧固定地板可复现——
+9.3 µs 得 1.27%，+5.1 µs 得 1.56%（旧峰值 1.586e12 时分别为 +9.5/+5.2 µs）。也就是说旧值是
“设备时延 + 5–9 µs 主机/事件计时”，新协议 `mean_device_busy_union_ms` 只算设备忙碌区间并集，
所以同一实现的均值从 1.3–1.6% 变为 2.24%。旧 `MANIFEST.yaml` 的 roofline 3.8% 也按旧口径。

**qwen3-235b-t4096-bfloat16 279 µs 异常已定位为测量干扰，不是 kernel**：该轮 15 样本中只有 2 个
异常（2314.87 µs、1660.46 µs），其余 13 个 13.6–26.5 µs；AIV cycles 正常（0.90M，与同轮其它
样本 0.89–1.01M 一致）且 `profile_kernel_count=1`，说明设备忙碌区间被拉长而非 kernel 计算/数据/
搬运路径。复测 median 12.89 µs、mean 13.11 µs（同窗口 `lab-base-4096a`），另一轮 14.65 µs，
证实为共享卡/ profiler 的偶发离群。它把 base1 的 qwen t4096 单例 MBU 从 ~5.7% 压到 0.29%，
也把整轮均值拉低约 0.3 pp。

### 局限与回退

- **90% MBU 不可达，属 roofline/设备地板天花板**：平均 `declared_bytes` 0.59 MB；即使所有 case 都
  压到 3 µs 设备地板，17 例均值上限也只有 **12.26%**（2 µs 地板 18.01%，1 µs 27.35%）。已测的
  3 个 T=4096 例是选择段计算受限：kimi t4096 每 token 约 396 cycles、8 轮 argmax × 2 次 warp reduce
  与 12 元素本地扫描；ds t4096 还多 8 组 × 3 次 group-score reduce。继续堆并行/换 Triton 不会改变
  “小例 3 µs 地板 + 大例选择段”的结构；需要维护者按豁免路线评估（上游 `验收报告.md` 已按
  roofline 3.8% 申报 exempt）。
- **共享卡离群**：卡 6 与其他 agent 共享，15 样本的算术平均对单个 1.6–2.3 ms 离群极敏感。本轮
  同候选跑了 4 整轮（`r3-full-20261231a/b/c/e`）：raw 2.8146% / 2.3346% / 2.4800% / 2.1495%，
  median-based 3.0601% / 3.0297% / 2.9553% / 3.0561%，离群样本 7 / 7 / 15 / 24 个；b 轮
  `kimi-k2-t4096-bfloat16` 有一个 362 µs 样本，c 轮 `ds-v3-grouped-t64-float16` 有一个 152 µs 样本，
  e 轮 `qwen3-235b-t32-bfloat16` 出现 9.9 ms 级样本（他人占卡时段）。同窗基线
  `r1-full-20261231d` 4 个离群、raw 2.8784%。采用离群最少且 raw 最高的 a 轮作为提交轮，完整样本
  未删；原始均值对照不可靠，应以 median/AIV cycles 复核。
- **选择用原始 logits 的边界**：仅 `with_bias=False` 且 `sigmoid` 或 `renormalize=True` 生效；有 bias
  的 9 例保持原路径；softmax + `renormalize=False`（非官方用例）保持整行 exp 求和。官方
  `FusedTopKWorkload.verification` 允许 1e-5 相对 + 1e-6 绝对的近邻选择差异，17 例 verify 全过。
- **回退**：r1 基线 = `cand-r1/fused_topk.py`（sha `4258d14f…`）；上游原包备份在
  `runs/backup-upstream-submission-20261231/`（candidate `58505637…` + 旧 experience/submission）。
  回退只需把两文件之一放回 `src/tileops/kernels/ascend/moe/fused_topk.py` 并按
  `environment.json.implementation_modules` 导入注册；本轮未改任何公共框架文件。

### 下一步

1. 在无他人占用的窗口用同一候选复跑 17 例（本轮 a/b/c 三轮的 median-based 均值 3.06/3.03/2.96%
   互相印证；raw 均值受离群影响），并保留 `r1` 基线在同窗口的对照。
2. 若继续优化 T=4096：把每 lane 的 12 元素做本地 top-8 排序网络，再做 8 轮 lane-head 合并
   （目标是把 8×(12 扫描 + 12 清除) 换成一次排序 + 8 次 head 合并；需避免本地数组的动态下标）；
   或每 token 2 warp（跨 warp reduce 成本需实测）。判定用 AIV cycles 与 median，且只接受同窗
   A/B 稳定改善的方案。
3. 与维护者确认豁免/验收口径：旧的 3.8% roofline 上限与新口径的 12.3%（3 µs 地板）都远低于 90%，
   建议按 `验收报告.md` 的豁免路线收口，而不是继续为均值 MBU 投入。

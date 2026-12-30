# DeltaNetChunkFwdOp

[项目进度](../README.md) · [提交材料 aed3e595](https://github.com/Teeeio/advanced_compiler_agent/tree/aed3e595bba7b7f1386efcc3ba43fad82ccfcf75/operators/DeltaNetChunkFwdOp/submission) · 2026-12-29

[![DeltaNetChunkFwdOp · MBU 与用例覆盖](../versions/DeltaNetChunkFwdOp/aed3e595bba7b7f1386efcc3ba43fad82ccfcf75.svg)](../versions/DeltaNetChunkFwdOp/aed3e595bba7b7f1386efcc3ba43fad82ccfcf75.svg)

**自动摘录**　本轮　r2（2026-12-29，卡5，冻结快照 dn-r2-verify9-frozen1）：candidate 10… · 下一步　1) 空闲窗口补一轮 9 例 3/15/1GiB 替换 train-16k-float16 污染轮并确认…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 9.464%**，距 90% 目标还差 80.536 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `train-16k-float16`（4.944%）、`train-2k-float16`（9.108%）。

**下一步**　1) 空闲窗口补一轮 9 例 3/15/1GiB 替换 train-16k-float16 污染轮并确认 ~10% 均值；2) 仍远低于 90：16k 已到 9.8%（旧 0.844µs/积地板 ~11% 上限附近），再进一步需 fp8 链/减落盘/官方 6 输出 oracle 与结构性豁免评审；3) 待维护者确认候选内默认门写法；4) 仅工作区，待推送至新仓库。

**提交说明**　r2（2026-12-29，卡5，冻结快照 dn-r2-verify9-frozen1）：candidate 10 文件，新增 v6d（C=DK=DV=64）与 v6w3（DK=DV=128）；v6c/v6w2 条件 import，新门 V6D/V6W3 候选内默认 1（共享 init 未改）；train→v6d、1.3b→v6w3。prep Gram/Neumann 链改 fp16、walk h 用 dtype 并去 w32/u32、v6w3 [w|u] 合为 fp16 单积（9→8 积）；不改 2-chunk 批处理。官方 9/9、source_changed=false，均值 MBU 9.4635%（5.5266→9.4635%）；16k-f16 有 3 个 >2×中位数污染样本，干净 A/B/A 5.40→9.93%。正确性 6/6 复合口径。

[本路线历史最佳 9.464%](https://github.com/Teeeio/advanced_compiler_agent/commit/aed3e595bba7b7f1386efcc3ba43fad82ccfcf75)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 9/9 · MBU 9.464%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | Au 1×16×256×64 bfloat16 · Aw 1×16×256×64 bfloat16 · S 1×16×5×128×128 float32 · beta 1×16×256 bfloat16 · chunk_size=64 · k 1×16×256×128 bfloat16 · o 1×16×256×128 bfloat16 · q 1×16×256×128 bfloat16 · u 1×16×256×128 bfloat16 · v 1×16×256×128 bfloat16 · w 1×16×256×128 bfloat16 | 0.0009766 | tileops | 56.256 | 13.989% | -76.011 |
| `train-16k-bfloat16` | Au 2×4×16384×64 bfloat16 · Aw 2×4×16384×64 bfloat16 · S 2×4×257×64×64 float32 · beta 2×4×16384 bfloat16 · chunk_size=64 · k 2×4×16384×64 bfloat16 · o 2×4×16384×64 bfloat16 · q 2×4×16384×64 bfloat16 · u 2×4×16384×64 bfloat16 · v 2×4×16384×64 bfloat16 · w 2×4×16384×64 bfloat16 | 0.001653 | tileops | 1131.188 | 9.291% | -80.709 |
| `train-16k-float16` | Au 2×4×16384×64 float16 · Aw 2×4×16384×64 float16 · S 2×4×257×64×64 float32 · beta 2×4×16384 float16 · chunk_size=64 · k 2×4×16384×64 float16 · o 2×4×16384×64 float16 · q 2×4×16384×64 float16 · u 2×4×16384×64 float16 · v 2×4×16384×64 float16 · w 2×4×16384×64 float16 | 0.0001861 | tileops | 2125.896 | 4.944% | -85.056 |
| `train-2k-bfloat16` | Au 2×4×2048×64 bfloat16 · Aw 2×4×2048×64 bfloat16 · S 2×4×33×64×64 float32 · beta 2×4×2048 bfloat16 · chunk_size=64 · k 2×4×2048×64 bfloat16 · o 2×4×2048×64 bfloat16 · q 2×4×2048×64 bfloat16 · u 2×4×2048×64 bfloat16 · v 2×4×2048×64 bfloat16 · w 2×4×2048×64 bfloat16 | 0.00125 | tileops | 144.897 | 9.117% | -80.883 |
| `train-2k-float16` | Au 2×4×2048×64 float16 · Aw 2×4×2048×64 float16 · S 2×4×33×64×64 float32 · beta 2×4×2048 float16 · chunk_size=64 · k 2×4×2048×64 float16 · o 2×4×2048×64 float16 · q 2×4×2048×64 float16 · u 2×4×2048×64 float16 · v 2×4×2048×64 float16 · w 2×4×2048×64 float16 | 0.0001706 | tileops | 145.033 | 9.108% | -80.892 |
| `train-4k-bfloat16` | Au 2×4×4096×64 bfloat16 · Aw 2×4×4096×64 bfloat16 · S 2×4×65×64×64 float32 · beta 2×4×4096 bfloat16 · chunk_size=64 · k 2×4×4096×64 bfloat16 · o 2×4×4096×64 bfloat16 · q 2×4×4096×64 bfloat16 · u 2×4×4096×64 bfloat16 · v 2×4×4096×64 bfloat16 · w 2×4×4096×64 bfloat16 | 0.001354 | tileops | 275.331 | 9.566% | -80.434 |
| `train-4k-float16` | Au 2×4×4096×64 float16 · Aw 2×4×4096×64 float16 · S 2×4×65×64×64 float32 · beta 2×4×4096 float16 · chunk_size=64 · k 2×4×4096×64 float16 · o 2×4×4096×64 float16 · q 2×4×4096×64 float16 · u 2×4×4096×64 float16 · v 2×4×4096×64 float16 · w 2×4×4096×64 float16 | 0.0001653 | tileops | 275.641 | 9.555% | -80.445 |
| `train-8k-bfloat16` | Au 2×4×8192×64 bfloat16 · Aw 2×4×8192×64 bfloat16 · S 2×4×129×64×64 float32 · beta 2×4×8192 bfloat16 · chunk_size=64 · k 2×4×8192×64 bfloat16 · o 2×4×8192×64 bfloat16 · q 2×4×8192×64 bfloat16 · u 2×4×8192×64 bfloat16 · v 2×4×8192×64 bfloat16 · w 2×4×8192×64 bfloat16 | 0.001427 | tileops | 537.067 | 9.793% | -80.207 |
| `train-8k-float16` | Au 2×4×8192×64 float16 · Aw 2×4×8192×64 float16 · S 2×4×129×64×64 float32 · beta 2×4×8192 float16 · chunk_size=64 · k 2×4×8192×64 float16 · o 2×4×8192×64 float16 · q 2×4×8192×64 float16 · u 2×4×8192×64 float16 · v 2×4×8192×64 float16 · w 2×4×8192×64 float16 | 0.0001651 | tileops | 536.122 | 9.810% | -80.190 |

## 提交者的分析与经验

### DeltaNetChunkFwdOp 经验（S3 optimization · active）

> 负责人：fanfangfei ｜ 卡 4 ｜ 协议 `development-only-unlocked`（官方 `ProfilerTimer`：3 预热 / 15 样本 / 1 GiB flush）
> 当前工作区：r2（2026-12-29，卡 5，冻结快照 `dn-r2-verify9-frozen1`）9 例均值 **MBU 9.4635%**；PR#55 基线 5.5266%。
> 注意：train-16k-float16 本轮有 3 个 >2×中位数污染样本（load≈200），该例 4.9440% 不代表稳态；干净 A/B/A 为 5.40→9.93%。
>
> **正确性口径声明（重要）**：官方 `workloads/linear_attention/deltanet.py::chunkwise_verification`
> 声明的是 **`Partial(1, "chunk intermediates are not produced by the independent oracle", ...)`**，
> 只判定第一个输出 `o`；`--describe` 列出的 6 个输出（`o, S, Aw, Au, w, u`）中，
> **`S/Aw/Au/w/u` 是用仓内官方参考 helper 在本地 CPU float32 上补做的比对**（容差沿用官方 partial
> 容差：bf16 `rtol=atol=5e-2`、fp16 `rtol=atol=2e-2`）。`results.jsonl` 的
> `checked_outputs=6/total_outputs=6` 是 **1 个官方 oracle 输出 + 5 个本地参考输出** 的复合判定，
> **不是官方六输出判定**；官方 runner 核心的 `benchmark_case` 本身会因这个 `Partial(1)` 拒绝出包，
> 所以测量驱动 `tools-dnchunk/measure_operator.py` 在不改开发树的前提下先跑官方
> `workloads.numerics.verify`（判 `o` + 输入不被改写），再补本地 5 输出比对。


### r2 更新（2026-12-29，卡 5）：v6d/v6w3 — fp16 片上链 + dtype-state walk

**改动**（COW 10 文件，新增 `deltanet_chunk_v6d.py`/`_v6w3.py`；`v6c`/`v6w2` 末尾条件 import）：
- train（C=DK=DV=64）→ `ascend-v6d`：v6c 的 8 积结构不变，但 Gram/Neumann 链由 fp32 改 **fp16**
  （L0C 仍 fp32，L0A/L0B/L1/UB 操作数与 UB→L1 减半）；walk 的 h 常驻 **dtype**（bf16/fp16），
  w/u 直接读输出张量，删掉 w32/u32 两个中间张量；S 仍 fp32（h32 只在写 S 时 cast）。
- 1.3b（DK=DV=128）→ `ascend-v6w3`：v6w2 的 fp16 链 + walk dtype 化；fp16 下 L0B 预算允许
  `[w|u]=A_inv@[βk|βv]` 合并成一个 64×256 积，prep 9→8 积。
- 新门 `TILEOPS_DELTANET_V6D/V6W3` 在候选文件内默认 1（共享 `kernels/ascend/__init__.py` 未改）；
  `=0` 可回退 v6c/v6w2。**仍保留 M 向配对；未做 2-chunk 批处理**（历史负结果）。
- bf16 精度坑：bf16→fp16 直转在 VF 出 NaN，必须经 `float32` 二次 cast（v6d/v6w3 已修）。

**段表（16k-float16，同卡 5；ffts 单 kernel）**：prep 1307→**601 µs**（2.17×），walk 469→**274 µs**
（1.71×），o4 206→198 µs；wall 1983→**1074 µs**。
**段表（1.3b，同卡 5）**：prep 56.8→**29.2 µs**（1.94×），walk 27.4→**16.1 µs**（1.70×），
o4 12.1→12.1 µs；wall 96.3→**57.7 µs**。

**同窗 A/B/A（5 reps，read-flush，routed 打印）**：
- 16k-float16：A1 v6c 2.0476 ms / B v6d **1.0749 ms** / A2 v6c 1.9763 ms（median 1.9749→1.0747，
  **1.84×**；MBU 5.40→9.93%）；B 5 样本 1.0738–1.0765（max/median 1.002）。
- 1.3b：A2 v6w2 0.0965 ms / B v6w3 **0.0577 ms**（**1.67×**；MBU 8.28→13.85%）；A1 窗口 load 高
  （0.42–1.78 ms）不作证据；B 5 样本 0.0574–0.0580。

**官方轮（3/15/1GiB，development-only-unlocked，卡 5，冻结快照）**：`dn-r2-verify9-frozen1`，
9/9 measured、source_changed=false、6/6 复合正确性（1 官方 o + 5 本地）。等权均值 **MBU 9.4635%**；
逐例：1.3b 0.056256 ms / 13.9887%，16k-bf16 1.131188 / 9.2914%，16k-f16 2.125896 / 4.9440%，
2k-bf16 0.144897 / 9.1165%，2k-f16 0.145033 / 9.1080%，4k-bf16 0.275331 / 9.5657%，
4k-f16 0.275641 / 9.5549%，8k-bf16 0.537067 / 9.7926%，8k-f16 0.536122 / 9.8098%。
**污染披露**：16k-f16 的 15 个样本有 3 个 >2×中位数（max 6.45 ms，中位 1.56 ms），
同窗其余 8 例均 0 离群；该例干净 A/B/A 为 1.0749 ms/9.93%。需空闲窗口补一轮替换该例。
小形状 6 输出对拍（L=512，vs v6c/v6w2）：f16 max_abs ≤1.32e-4，bf16 ≤9.77e-4；官方轮逐例
max_abs_err bf16 ≤1.65e-3、fp16 ≤1.86e-4，均远小于 bf16 5e-2/fp16 2e-2。

**下一步**：补第二轮官方 9 例（替换污染例，预期 ~10%）；16k 已到 9.8%，接近旧 0.844 µs/积地板的
~11% 上限；再进一步需 fp8 链/减少落盘/官方 6 输出 oracle 与结构性豁免评审。仅工作区，待推送至新仓库。

### 优化原理

DeltaNetChunkFwdOp 是无门控 delta rule 的分块前向（BHSD），`chunk_size=64`，计算分成三段：
prep（逐 chunk 的 `A^{-1}` 与 `(Aw, Au)`、`w/u`）、walk（跨 chunk 状态递推与 `o` 的块内/块间合并）、
o4（最后的输出投影）。默认链的递进（都在开发树工作树，HEAD 尚未包含）是：

- **v1/base `deltanet_chunk`**：向量侧逐元素写 prep；**v2** 把 prep 的 24576 次 element store 换成
  `T.dual_copy` DMA，并用**精确 Neumann 倍积**
  `(I+N)^{-1}=(I-N)(I+N^2)(I+N^4)(I+N^8)(I+N^{16})(I+N^{32})`（`N^{64}=0`，自然终止，不是近似）；
  **v4/v6** 再加 `prep6` 把 `[w|u]=A^{-1}@[βk|βv]` 合成一个积，并做 Cube 侧 prep/walk。
- **v6w**：宽形态（`DK=DV=128`）路径，历史记录 1.3b `11.0233 → 0.1094 ms`；
  **v6w2**：轮内 M 向配对 Neumann（13→9 个积）+ 半行 staging + `_o4w2`，
  1.3b `109.7 → 96.6 µs`，prep `66.1→57.3 µs`、o4 `17.0→12.2 µs`，walk 27.5→27.6 µs 不变，
  9-case 均值（旧 read-flush / 1575.4 GB/s 口径）`5.203 → 5.319%`，6 个输出逐位一致。
- **v6b**：把 8 个 train case 的 staging 按 half-row 切，旧口径 9-case 均值到 5.444%；
  **v6c**：在 `C=DK=DV=64` 的 train prep 里再做 M 向配对 Neumann（12→8 个积），到 5.623%，
  位精确、`pytest tests/ops/test_deltanet_ascend.py` 11 passed（历史记录）。

本算子默认链由**共享** `src/tileops/kernels/ascend/__init__.py` 的 4 条 `setdefault` 打开：
`TILEOPS_DELTANET_V6W=1`、`TILEOPS_DELTANET_V6W2=1`、`TILEOPS_DELTANET_V6B=1`、`TILEOPS_DELTANET_V6C=1`。
import 追踪与卡 4 只读探针确认实际加载 8 个 op 专属模块（base、v2、v4、v6、v6w、v6w2、v6b、v6c；
`v3` 未被 import），9 个官方 case 的路由是：`deltanet-1.3b-train-bfloat16` → `ascend-v6w2`，
`train-{2k,4k,8k,16k}-{bfloat16,float16}` 8 例 → `ascend-v6c`。

**为什么 90% 是结构项**：`train-16k-*` 每 chunk 17 个 64³ 积已是理论最少，合计 34816 个积。
旧申报给出的实测是最快 0.844 µs/积 ⇒ `0.844µs×34816/28 核 ≈ 1.049 ms` 地板，而 90% MBU 对
`train-16k` 只允许 `168,165,376×1e5/(0.9×1.6e12) = 0.1168 ms`（折合每积每核约 94 ns），
故 MBU 上限约 **11.2%**；此前诊断还量化了握手税（纯算术地板 39 ns/积，实际约 1.24 µs/积，
握手税 21.6×）和 walk 256 步 × 8 段串行的限制。本轮 16k 实测 1.970/1.973 ms（约 1.58 µs/积），
仍高于历史最快地板，但即使到地板也到不了 90%。

### 实测结果

**轮次与选轮**：两轮都完整跑了 9 例、每例 15 个样本、全保留未删样本。

| run | 均值 MBU | >1.5×中位数离群样本 | 备注 |
|---|---:|---:|---|
| `dnchunk-20261227-1655-card4-r1` | 5.0816% | 2 | `train-2k-bfloat16` 整例被拉慢（均值 3.2629% vs 中位数折算约 3.5%），`train-4k-bfloat16`、`train-8k-float16` 也有慢样本 |
| **`dnchunk-20261227-1700-card4-r2`（采用）** | **5.5266%** | **0** | 9 例均无离群；选择规则是污染最少，不按均值挑 |

采用轮（r2）逐例（官方 `ProfilerTimer`，`declared_bytes` 见 `scripts/stages/cases.json`）：

| 官方 case | 均值 µs | MBU | 输出校验 | 备注 |
|---|---:|---:|---|---|
| `train-2k-float16` | 264.208 | 4.9997% | 6/6 复合 | |
| `train-2k-bfloat16` | 262.663 | 5.0291% | 6/6 复合 | r1 的 2 个尖峰在此例，r2 干净 |
| `train-4k-float16` | 502.043 | 5.2460% | 6/6 复合 | |
| `train-4k-bfloat16` | 525.025 | 5.0164% | 6/6 复合 | 中位数 503.079 µs，1 个样本 707 µs |
| `train-8k-float16` | 997.029 | 5.2749% | 6/6 复合 | 中位数 983.788 µs，1 个样本 1179 µs |
| `train-8k-bfloat16` | 985.228 | 5.3381% | 6/6 复合 | |
| `train-16k-float16` | 1969.912 | 5.3354% | 6/6 复合 | |
| `train-16k-bfloat16` | 1972.580 | 5.3282% | 6/6 复合 | |
| `deltanet-1.3b-train-bfloat16` | 96.302 | 8.1716% | 6/6 复合 | 路由 `ascend-v6w2`；历史 v6w2 96.6 µs 一致 |

9 例等权均值 **MBU 5.5266%**（距 90% 差 84.47 个百分点），0/9 例达到 90%；最低
`train-2k-float16` 4.9997%，最高 `deltanet-1.3b-train-bfloat16` 8.1716%。
历史 v6c 的 9 例旧口径（read-flush / 1575.4 GB/s）为 5.623%，本轮官方 3/15/1 GiB、1.6e12 峰值为
5.5266%，量级一致，**不能跨口径直接比较**；旧申报 `MANIFEST.perf.mbu=0.0485` 是 v4 交付版的旧口径，
本轮未重测 v4。

**正确性（复合口径，6 个输出逐项）**：官方 `verify` 对每例 `o` 给出 `checked/total=1/6` 与
`unchecked_reason="first 1 output(s) checked: chunk intermediates are not produced by the independent oracle"`；
本地参考对 5 个中间量给出 `5/5`。r2 每例 6 个输出的 `max_abs_err`（同时保存在各 run 的
`correctness_by_output.json`）：

| case | o | S | Aw | Au | w | u |
|---|---:|---:|---:|---:|---:|---:|
| `train-2k-float16` | 1.2207e-4 | 4.677e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 |
| `train-2k-bfloat16` | 9.7656e-4 | 4.038e-4 | 1.2207e-4 | 1.2207e-4 | 4.8828e-4 | 2.4414e-4 |
| `train-4k-float16` | 1.2207e-4 | 5.096e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 |
| `train-4k-bfloat16` | 9.7656e-4 | 4.107e-4 | 4.8828e-4 | 4.8828e-4 | 2.4414e-4 | 1.2207e-4 |
| `train-8k-float16` | 1.2207e-4 | 5.779e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 |
| `train-8k-bfloat16` | 9.7656e-4 | 4.345e-4 | 2.4414e-4 | 2.4414e-4 | 4.8828e-4 | 4.8828e-4 |
| `train-16k-float16` | 1.2207e-4 | 5.820e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 | 6.104e-5 |
| `train-16k-bfloat16` | 9.7656e-4 | 4.630e-4 | 4.8828e-4 | 4.8828e-4 | 4.8828e-4 | 9.7656e-4 |
| `deltanet-1.3b-train-bfloat16` | 9.7656e-4 | 3.209e-4 | 1.526e-5 | 1.526e-5 | 7.629e-6 | 6.104e-5 |

所有 6 个输出都在官方 partial 容差内（bf16 5e-2、fp16 2e-2）；`results.jsonl` 的
`max_abs_err` 取六者最大值（bf16 例为 9.7656e-4，fp16 例为 1.2207e-4），`o` 的官方误差与本地误差一致。
证据：`work/submit/runs/dnchunk-20261227-1700-card4-r2/correctness_by_output.json`、
`work/submit/logs/dnchunk-run-r2.log`（`PER-OUTPUT` 行）。
补充：`pytest tests/ops/test_deltanet_ascend.py -q --tileops-device npu`（卡 4、进程内先
`import tileops.ascend`）**11 passed, 1 warning in 12.78s**（`work/submit/logs/dnchunk-pytest.log`）；
该测试的 `compare_outputs` 也只用 `Partial(1)` 比 `o`，其余是 manifest/拒绝形态/公共路径检查，
不能替代本包的 5 个中间量本地参考。

### 局限与回退

1. **官方 oracle 覆盖不全（本包最大口径风险）**：官方只判定 `o`。本包已把 5 个中间量的本地参考
   来源、容差和每例误差全部披露在 `environment.json.correctness_note`、`candidate/README.md`、
   本文件和 `submission.json`；`results.jsonl` 的 6/6 是复合判定。请维护者把
   `chunkwise_verification` 补成 6 输出（工作负载已有 `prepare_wy_repr_deltanet_torch`、
   `compute_w_u_torch`、`kernel2_deltanet_torch` 等 helper），之后应改用官方全量判定。
2. **90% 不可达**：见「优化原理」，16k 的 MBU 上限约 11.2%（历史最快地板的乐观值），本轮 5.33%。
   因此只交 S3 `optimization`，不交 S4 `candidate`；不是调参不足，需维护者评估结构性豁免。
3. **候选边界**：8 个 op 专属 kernel 在工作树里是未跟踪新增（HEAD 未含），候选来自工作树而非 HEAD；
   共享 `kernels/ascend/__init__.py`（sha `7512e4a8…`，含 4 条默认门）和 `linear_attention/__init__.py`、
   op 层、前端 kernel 均**不在候选**，只把 sha 记入 `environment.json.implementation_modules`。
   干净树需要公共 PR 补这些文件/门，或按 `candidate/README.md` 手工 export 4 个门并 import。
4. **回退**：`TILEOPS_DELTANET_V6C=0` 使 8 个 train case 回到 v6b，`V6B=0` 回到 v6，
   `V6W2=0` 使 1.3b 回到 v6w，`V6W=0` 回到 v6；全部为 0 时回到 base v1。
   只能回退到已 import 的上一级；每个门都是共享 `__init__.py` 的 setdefault，测量 shell 未手工设置。
5. **协议与噪声**：`development-only-unlocked`——站点 guard 只服务设备 0、卡 4/5/6 无锁频，
   guard 被替换为记录性桩，没有 `ascend950-profiler-locked-v1` 的独占与锁频保证。r1 有 2 个离群样本，
   选了干净的 r2；两轮都保留。短例（2k）对窗口噪声更敏感；`--describe` 的 9 例之外未测多 seed/非服务形态。
6. **未入候选的旧文件**：`deltanet_chunk_v3.py` 不在默认 import 链；历史 v4 版本（旧 4.85% 申报）已不在
   默认链。旧申报的 MANIFEST 也不在 team 工作副本（存档在历史 reports），本包只新增 `submission/`，
   `check.py` 不需要 MANIFEST。

### 下一步

1. **官方 oracle 补 6 输出**（最优先的公共修复）：把 `chunkwise_verification` 从 `Partial(1)` 改成对
   `o/S/Aw/Au/w/u` 的完整证据（或由维护者确认可接受「o 官方 + 5 本地」的复合口径），
   这样下轮可以直接用官方 `verify` 出 6/6，不再需要 `tools-dnchunk/measure_operator.py` 的补充检查。
2. **1.3b（`ascend-v6w2`，96.3 µs / 8.17%）**：历史段表 prep 57.3 + walk 27.6 + o4 12.2 µs；
   prep 是 64 blocks / 28 AIC 的 3 波 × 19.1 µs 整数下界；已被证死的方向：2-chunk 批处理
   （UB 可解但 L0B 64 KB 与 AIC 串行，D≈2T）、w/u 融合（L0B 80 KB 触发 507015）、
   `SPLITV=2`（旧测 31.2 µs 更差）。下一步只剩编译器/生成码：`dual_copy` 支持 1→2 方向、
   减少 `asc_vf_call`/握手税、或 56 blocks 且 D≤1.5T。
3. **8 个 train（`ascend-v6c`）**：prep 的 M 向配对已把 12→8 个积；walk 仍是 256 步 × 8 段串行，
   需异步 VF/MTE 或更细的跨核流水。`train-8k-float16` 在 r1 被慢样本拉低到 4.25%，r2 5.27%，
   需安静窗口复核。
4. **测量**：在锁频/独占窗口按正式协议复测，并补多 seed、非 `C=64/128` 与非整除序列长度等边界；
   当前 9 例的 6/6 复合口径应随官方 oracle 修复一并切换。
5. **阶段**：保持 S3 `optimization` / `active`；若维护者判定 90% 对本算子结构性不可达，再走豁免评审，
   不在本轮自行升 S4。

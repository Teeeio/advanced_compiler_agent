# SSDStatePassingFwdOp

[项目进度](../README.md) · [提交材料 1f4869fb](https://github.com/Teeeio/advanced_compiler_agent/tree/1f4869fb01673b5a0fa7298a9a551992c8cecceb/operators/SSDStatePassingFwdOp/submission) · 2026-12-29

[![SSDStatePassingFwdOp · MBU 与用例覆盖](../versions/SSDStatePassingFwdOp/1f4869fb01673b5a0fa7298a9a551992c8cecceb.svg)](../versions/SSDStatePassingFwdOp/1f4869fb01673b5a0fa7298a9a551992c8cecceb.svg)

**自动摘录**　本轮　候选为 14 个 mamba/ssd_passing*.py，激活门在共享… · 下一步　1) 独占/锁频窗口用同一驱动复测 6 例，并做默认 vs 交付版同窗 A/B/A；2) 对 2p7b…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 6 例，正确性通过 6 例。

**平均 MBU 63.449%**，距 90% 目标还差 26.551 个百分点。

已测 6 例中，2 例的 MBU 达到 90%。最低的两例依次为 `mamba2-1p3b-init-bfloat16`（17.414%）、`mamba2-1p3b-bfloat16`（22.342%）。

**下一步**　1) 独占/锁频窗口用同一驱动复测 6 例，并做默认 vs 交付版同窗 A/B/A；2) 对 2p7b 做逐段消融、flat 研究 9.14 轮尾波，1p3b 评估 90% 目标的结构性豁免；3) 把共享 kernels/ascend/__init__.py 的 env 门作为公共改动单独提评审；4) 补多 seed 与非官方 shape 验证。

**提交说明**　当前默认链：route(chunks<=16 整平面 SimdVF / >16 tuned depth32) + L2 store=0 + 1p3b 双 head work/fast_exp + 2p7b tuned L2 + X/A/Init load=4 + flat blocks=256；候选为 14 个 mamba/ssd_passing*.py，激活门在共享 kernels/ascend/__init__.py，未随 candidate（公共改动另提）。卡 6 用官方 verify + ProfilerTimer(3/15/1GiB, development-only-unlocked) 测 6 例 3 轮，选污染最少轮：正确性 6/6（2/2 输出），均值 MBU 63.45%；1p3b 四例 17–24%（launch 地板+三段串行锁死），2p7b 144.86%、flat 148.99%（已超读墙）。

[本路线历史最佳 63.449%](https://github.com/Teeeio/advanced_compiler_agent/commit/1f4869fb01673b5a0fa7298a9a551992c8cecceb)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 6/6 · MBU 63.449%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | 2.98e-08 | tileops | 2.303 | 22.342% | -67.658 |
| `mamba2-1p3b-flat-float32` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×8192 float32 · initial_states 1×64×8192 float32 · prev_states 1×16×64×8192 float32 · states 1×16×64×8192 float32 | 5.96e-08 | tileops | 29.914 | 148.986% | +58.986 |
| `mamba2-1p3b-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | 2.98e-08 | tileops | 2.170 | 23.710% | -66.290 |
| `mamba2-1p3b-init-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | 2.98e-08 | tileops | 3.073 | 17.414% | -72.586 |
| `mamba2-1p3b-init-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | 2.98e-08 | tileops | 2.288 | 23.383% | -66.617 |
| `mamba2-2p7b-float16` | dA_chunk_cumsum 2×80×128 float32 · final_states 2×80×128 float32 · prev_states 2×128×80×128 float32 · states 2×128×80×128 float16 | 0 | tileops | 6.857 | 144.859% | +54.859 |

## 提交者的分析与经验

### 优化原理

`SSDStatePassingFwdOp` 沿 chunk 维做逐元素递推：`Prev[c] = state`，
`state = exp(A[c]) * state + X[c]`，最后写 `Final`；输入 `X`/可选 `Initial`，输出
`Prev`（每 chunk 一份 fp32）与 `Final`。6 个官方 case 都是访存受限型（AI 约
0.2–0.3 FLOP/byte），主指标是 MBU ≥ 90%。

难点是结构性而非算术的：

- `mamba2-1p3b-*` 四个小例（`bfloat16`、`float16`、两个带 initial 的变体）必需字节仅
  0.82–0.86 MB，90% 目标延迟只有 0.579 µs，而空 kernel（grid=32）的地板实测约 1.23 µs；
  再加上「载入约 0.47 µs + SimdVF 约 0.59 µs + 写回约 0.35 µs」三段数据相关串行，实际落在
  2.2–2.4 µs（约 20–23% MBU）。地板本身已大于 90% 目标延迟，因此 90% 对这四例不可达。
- `mamba2-2p7b-float16`（15.89 MB）与 `mamba2-1p3b-flat-float32`（71.31 MB）已超过只读带宽
  墙：输出写被 L2 写分配吸收后，按声明字节算的 MBU 可 > 100%（本轮 144.86% / 148.99%）。

当前默认链在本轮候选里的实现（14 个 `kernels/ascend/mamba/ssd_passing_*.py`）：

1. **整 chunk 平面 UB + SimdVF**：一个 work 把某列块的整个 chunk 平面 `X`/`Y` 用 2D DMA
   搬入 UB，在一个 `T.SimdVF` 内完成递推（64 列一组，state 常驻向量寄存器跨 chunk），
   一次写回，取代逐 chunk 小 DMA/VF。
2. **shape route**：`chunks <= 16` 走整平面 `simd` 链，`chunks > 16` 走 `tuned` 链（tile=512、
   slab depth=32、blocks=40；副本不改变递推顺序与算术）。
3. **L2 store 策略**：`Y`/`Final` 的 store 由 TileLang 默认 `l2_cache_ctrl=4` 改成 0
   （写回并分配进 L2）；flat 上收益最大，1p3b 用多 head builder 吸收这部分改动。
4. **1p3b 多 head work**：两个 head 合成一个 work（64 heads → 32 works，一 work 一 block），
   把 `vexp` 放进 SimdVF（`fast_exp=1`）；**2p7b tuned L2**：`Y`/`Final` store 改为 0。
5. **L2 load 策略**：对 chunks>16 或 fp32 的调用，`X`/`A`/`Init` 的 GM→UB load 改为
   `load=4`（NOTALLOC_KEEP），避免读流把 write-allocate 的 `Y` 挤出 L2；1p3b 四例不被
   load4 包装器接管（保持 L2 链）。
6. **flat 的 blocks**：works=512 时 blocks 从 512 降到 256（每 block 两个 work），减少块启动
   次数；小例不受影响。

这些改动只动 cache 策略、tile/block 映射与 VF 内指令，不改 op/call spec；同一套 `simd` /
`tuned` 算术在历史记录中与默认实现 bit-exact（本轮 6 例官方 verify 全部 2/2 输出通过）。

激活门（`TILEOPS_SSD_*` 的 setdefault、14 个模块的 import 与 `ssd_passing_route.install()`）在
共享文件 `src/tileops/kernels/ascend/__init__.py`，它同时门控其他算子，属于公共改动，**未放进
candidate**，需单独评审；候选只包含 14 个 `ssd_passing_*.py`。

### 实测结果

本轮用卡 6，正确性走官方 `benchmarks.ascend.runner.benchmark_case`（官方 seed、官方 workload
输入、`prev_states`/`final_states` 逐一对照参考实现），计时走官方
`benchmarks.ascend.timing.ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
`mean_device_busy_union_ms`，峰值 1.6e12 B/s 与 378.4704e12 FLOP/s）。站点 guard 只认设备 0 且
本机没有锁频配置，所以协议如实记为 `development-only-unlocked`。

共跑了三轮（每轮 6 例 × 15 样本，全部保留、没有删除尖峰），卡 6：

| 轮次 | run-dir | 等权均值 MBU | 样本 >1.5×本 case 中位数 |
|---|---|---:|---:|
| 1 | `ssd-20261226-1838-card6-r1` | 55.3243% | 8 |
| 2 | `ssd-20261226-1852-card6-r2`（提交采用） | 63.4488% | 2 |
| 3 | `ssd-20261226-1832-card6-r3` | 59.9929% | 3 |

按污染计数最少选第 2 轮（不按均值挑）。第 2 轮 6 例全部 `measured`，正确性
`checked_outputs = total_outputs = 2`：

| case | latency_ms | MBU | max_abs_err |
|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | 0.002303 | 22.3424% | 2.98e-08 |
| `mamba2-1p3b-flat-float32` | 0.029914 | 148.9855% | 5.96e-08 |
| `mamba2-1p3b-float16` | 0.002170 | 23.7095% | 2.98e-08 |
| `mamba2-1p3b-init-bfloat16` | 0.003073 | 17.4136% | 2.98e-08 |
| `mamba2-1p3b-init-float16` | 0.002288 | 23.3826% | 2.98e-08 |
| `mamba2-2p7b-float16` | 0.006857 | 144.8592% | 0.0 |

**6 例等权均值 MBU 63.4488%**（MFU 约 0.03–0.20%，无判别意义）。即 4 个 1p3b 例被 launch 地板与
三段串行下限锁死在 17–24%，`mamba2-2p7b-float16`（144.86%）与 `mamba2-1p3b-flat-float32`
（148.99%）已超过只读带宽墙；90% 的整算子均值要求 1p3b 四例接近 90%，与实测地板矛盾。

与历史口径的关系：此前的 63.65% 是 read-flush、5 repeats、分母 1575.4 GB/s 的口径，按 1.6e12
换算约 62.7%；本轮官方 flush 的 3/15/1 GiB 口径下提交轮 63.45%，两者量级一致。历史交付版基线
（guoyihua 交付版）在该旧口径下为 38.64%，默认 `passing_v2` 为 9.85%；本轮没有在官方口径下
重测这两个基线，故只作历程参考。

第 2 轮仍有 2 个尖峰：`mamba2-2p7b-float16` 均值 6.857 µs / 中位数 6.424 µs，
`mamba2-1p3b-init-bfloat16` 均值 3.073 µs / 中位数 2.368 µs（单个约 7× 样本）。同 15 条样本按
case 中位数折算的均值为 66.28%，只作噪声诊断，不用于计分。

补充正确性验证（与三轮测量同环境、卡 6）：`pytest tests/ops/test_mamba.py -k state_passing
--tileops-device npu` 8 passed，覆盖 batch 1/2、num_chunks 2/4/16、d_state 32/64 以及
8192 宽状态的小用例。该命令需要先 `import tileops.ascend` 注册 Ascend 后端（本机 venv 未安装
tileops distribution，入口点不生效），并显式传 `--tileops-device npu`（默认仍是 cuda）。

### 局限与回退

- **S3，不是 S4**：6 例均值 63.45% 低于 90% 目标，差距几乎全部来自四个 1p3b 小例的物理地板。
  1p3b 的 90% 目标延迟 0.579 µs 小于空 kernel grid=32 地板 1.23 µs，且 kernel 写法已到
  「地板 + 0.47 + 0.59 + 0.35」的串行下限；再上抬需要硬件/运行时降低 launch 与 DMA 往返延迟，
  或由维护者评估结构性豁免，不能靠继续调 tile 达成。2p7b/flat 已超读墙，也不应通过虚增声明
  字节或牺牲其他 case 来换均值。
- **激活门不在候选内**：共享 `src/tileops/kernels/ascend/__init__.py`（sha256
  `7512e4a8...`）同时门控其他算子，需单独提公共改动评审；只应用 `candidate/` 而不设 env 或
  共享门时 14 个模块不生效。它的 sha 已写进 `environment.json.implementation_modules`。
- **未锁频、无独占**：三轮均值在 55.32%–63.45% 间波动；1p3b 只有 2–3 µs，窗口尖峰即可把均值
  拉低数个百分点（第 1 轮 8 个 >1.5× 中位数样本，第 2 轮 2 个）。没有伪造 locked 协议，
  也未删样本；需要独占和锁频窗口复核。
- **负结果保留为默认关闭的门**：`TILEOPS_SSD_EXP`（exp 去重）、`TILEOPS_SSD_SLAB`
  （块内 2-slab）、`TILEOPS_SSD_L2_PIPE`（pipelined）；对应模块随包装器被 import 但默认不执行。
  `load=6`（NOTALLOC_DROP）会破坏输入张量，禁止使用；`store=8` 与 2p7b 的 depth/blocks/tile
  重扫均为反向结果。
- **覆盖边界**：只对 6 个官方 shape 做了官方 verify 与计时，多 seed 与其他
  chunk/head/width 组合未测；`tests/ops/test_mamba.py -k state_passing` 的 8 个小用例已通过，
  但未跑全文件。直接 `pytest` 在本机 venv 不会加载 Ascend 入口点（`known targets for this
  op: []`），需先 `import tileops.ascend` 并传 `--tileops-device npu`。
- **回退**：候选不改公共 op 接口；把对应 env 门置 0 即可逐步退回（`TILEOPS_SSD_LOAD=0`
  回 load 默认 0，`TILEOPS_SSD_L2_FLATBLK=0` 回 flat blocks 512，`TILEOPS_SSD_L2=0` 关 L2 链，
  `TILEOPS_SSD_PASSING_ROUTE=0` 回交付的 `scans.py`/`chunks.py` 链）。移除 14 个候选文件或
  不设置共享门也会回到交付版默认。

### 下一步

1. 争取独占且可锁频的窗口，用同一驱动复测 6 例，并把 protocol 从
   `development-only-unlocked` 升到 `ascend950-profiler-locked-v1`；同窗口做当前默认与
   guoyihua 交付版的 A/B/A，给出可信的累计收益。
2. 对 `mamba2-2p7b-float16` 做逐段消融（6.4–6.9 µs 的载入/exp/写回拆分），确认是否还有
   0.5 µs 级可省段；flat 只追 8.6% 尾波（works=512/56 核 = 9.14 轮），不再扫已知反向的
   cols/blocks/双缓冲。
3. 对四个 1p3b 例确认平台地板；若确认不可降，向维护者申请结构性豁免或保持 S3 记录，
   不要为了均值去改声明字节口径。
4. 把共享 `kernels/ascend/__init__.py` 的 env 门拆成独立公共改动提评审；补多 seed 与
   非官方 shape 的正确性验证，再决定是否具备 S4 条件。

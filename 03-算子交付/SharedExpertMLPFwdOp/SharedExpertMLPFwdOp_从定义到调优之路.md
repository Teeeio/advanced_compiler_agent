# SharedExpertMLPFwdOp（共享专家 MLP 前向）— 从定义到调优之路

> 面向专家评审的完整技术报告 · Ascend950PR_9579（28 Cube / 56 Vector, CANN 9.2.1, tilelang 0.1.15）
> 交付件快照 sha256：`44625cdd74d14e09a01892d3ce521828f6e56a7658ba0b8c619de4f58ba8db39`（2026-12-28 round 6）
> 说明：2026-11-30 生产报告（`20261130_065220_980157_SharedExpertMLPFwdOp`）数据已冻结在 `perf/perf.json` / `MANIFEST.yaml`；
> round 5/6 为本机无锁频 `msopprof` 口径（`Task Duration` 单次算子调用，每 case 3–5 rep 中位或同会话交替 A/B 6 样本中位）。
> 文中涉及同一 case 的不同口径时均标明来源。

---

## 0. 一页速览

| 项 | 结论 |
|---|---|
| 算子 | `output = down(silu(hidden @ gate.T) * (hidden @ up.T))`（MoE 共享专家前向，bf16/fp16，fp32 累加，边界一次舍入） |
| 用例 | 6 个 manifest case：2 个 prefill（compute-bound）+ 4 个 decode/tiny（memory-bound） |
| 主指标演进 | `kimi-k2-t512`：初版 2147 µs（MFU 50.02%）→ **1135.0 µs / MFU 94.62%**（round6 快照；验收主 case MFU 94.59% 冻结口径） |
| compute 类 2 例平均 MFU | 基线 round4 92.65% → round5 **93.13%**（≥90% 目标） |
| 全 6 例算术平均（round6 快照） | **MFU 36.757% / MBU 67.175%**；4 个访存型 case 平均 MBU 86.564%（冻结生产报告为全 6 例 MFU 36.462% / MBU 66.726%） |
| 精度 | 官方 25/25 用例 pass，worst rel_err = 0.000977（阈值 0.01，PyTorch golden）；kernel 自带 `--level all`（L0/L1/L2/boundary）`[PRECISION_PASS]` |
| 关键杠杆（按轮次） | ① tile 256×256×128 + 融合 gate/up epilogue ② SFU `ftz_true` ③ M 区域分派（decode 填一波）④ persistent round-robin grid ⑤ L2 写提示 `WBH_FV`（down GEMM 输出） ⑥ decode down GEMM N-tile 自动填满单波 |
| 物理上限 | 4 个访存型 case 的 MFU roofline 上限仅 0.42% / 13.41% / 13.41% / 13.36%，故“全 6 例算术平均 MFU”上限约 40.1%，90% 只在 compute 类/主 case 口径下可达 |

---

## 1. 定义、规格与口径

### 1.1 数学定义

输入：
- `hidden: [T, H]`（bf16 / fp16）
- `w_gate_up: [2S, H]`（前 S 行为 gate 权重，后 S 行为 up 权重）
- `w_down: [H, S]`

计算：
```
gate = hidden @ w_gate_up[:S].T        # [T, S]，fp32 累加
up   = hidden @ w_gate_up[S:].T        # [T, S]，fp32 累加
act  = (silu(gate) * up) -> 输入 dtype  # [T, S]（Stage 3 契约：在输入 dtype 物化）
out  = act @ w_down.T                  # [T, H]，fp32 累加，最后一次舍入到输入 dtype
```
等价写法：`out = down(silu(hidden @ gate.T) * (hidden @ up.T))`。

**数值契约**：全链 fp32 累加、边界一次舍入；silu 在 fp32 内完成（`(g*u)/(1+exp(-g))`），
SFU `vexp/vdiv(ftz_true)` 至多引入 1 ulp 误差，gate/up 乘积与算子级归一化误差不变
（Stage 3 容差：`atol=rtol=1e-2`，`NSE ≤ 1e-4`；官方 25/25 pass，worst `rel_err=0.000977`）。

### 1.2 6 个 manifest 用例与 roofline 参数

| workload | T | H | S | dtype | FLOPs | 声明字节 | AI (FLOP/B) | 类别 | MFU 上限 |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| kimi-k2-t1 | 1 | 7168 | 18432 | bf16 | 0.79 G | 792.75 MB | 1.00 | memory | 0.42% |
| kimi-k2-t512 | 512 | 7168 | 18432 | bf16 | 405.93 G | 807.40 MB | 502.76 | compute | 100% |
| ds-v3-t32-bf16 | 32 | 7168 | 2048 | bf16 | 2.82 G | 89.00 MB | 31.67 | memory | 13.41% |
| ds-v3-t32-fp16 | 32 | 7168 | 2048 | fp16 | 2.82 G | 89.00 MB | 31.67 | memory | 13.41% |
| ds-v3-t4096 | 4096 | 7168 | 2048 | bf16 | 360.83 G | 205.52 MB | 1755.67 | compute | 100% |
| glm45-t32 | 32 | 5120 | 1536 | bf16 | 1.51 G | 47.84 MB | 31.57 | memory | 13.36% |

- `FLOPs = 6·T·S·H + 6·T·S`（gate/up/down 两次 2TSH 加 6 次逐元素 gated 乘加），`bytes = 2·(2TH + 3SH)`（输入+权重+输出一次读/写）。
- 指标：`MFU = FLOPs / (T_op·378e12)`，`MBU = bytes / (T_op·1.6e12)`；950PR 站点峰值 378 TFLOPS（28 Cube）、HBM 1.6 TB/s，**平衡算术强度 AI = 236.2 FLOP/B**。
- `T_op` = 一次算子调用内全部 kernel launch 的 `Task Duration(us)` 之和（常规路径 2 个 launch：`gate_up_fused_kernel` + `gemm_nt_kernel`；`kimi-k2-t1` 因 M=1 走 3 个 launch：gate/up GEMM + `silu_mul_kernel` + down GEMM）。
- **判定口径**：验收`other`类看 MFU 达标线 90%（主 case `kimi-k2-t512`，冻结生产报告 94.59%，`verdict=direct`）；
  另外 4 个访存受限 case 的 MFU 被 roofline 封死，应按 MBU 解释（MBU 是证据列，不参与判定）。

---

## 2. 实现结构（交付 kernel 快照）

自包含单文件 `perf_opt/SharedExpertMLPFwdOp.py`（由 `shared_expert_mlp.py` 包装器选中，Stage 3 模块保留为回滚源）：

1. **`_gemm_nt_gate_up_program`（gate/up 融合 GEMM + 门控 epilogue）**
   - 一个 block 同时算 gate tile 与 up tile（两个 fp32 L0C 累加器，`bm×bn/2` 面板），
     `T.dual_copy` 把两个 L0C 累加器分别送入两个 AIV UB bank，`T.SimdVF` 里以 fp32 计算
     `silu(g)*u = (g*u)/(1+exp(-g))`（`precision=SFU="ftz_true"`），再 `T.dual_copy` 舍入回输入 dtype 写回 `OUT [T,S]`。
   - 消除中间张量 `[T,2S]` 与独立激活 launch；要求 exact tiles（`m % block_m == 0, s % block_n == 0`）与 `block_n % 64 == 0`。
2. **`_gemm_nt_program`（down GEMM，`C = A @ B^T`）**
   - L1-operand GEMM：`A[bm,bk] × B[bn,bk]^T`，`block 256×256×128`、`num_stages=3`（prefill 默认）；
     可选 split-K fp32 partial-sum 路径（默认关闭 `TUNED_SPLIT_K=1`）；fixpipe 输出 `T.copy(c0, C...)`
     （round 5 起在该 store 加 `l2_cache_ctrl="WBH_FV"`）。
3. **`_build_silu_mul`（独立门控激活）**：非 exact tile / 未融合路径的 fallback（`kimi-k2-t1` 使用）。
4. **`_build_reduce`（split-K reduce，可融合 silu_and_mul）**：仅显式请求 split-K 时构建（本 manifest 默认不用）。
5. **区域化配置（`_region_defaults` / `default_config`）**

| 区域 | 判据 | 关键配置 |
|---|---|---|
| tiny | M ≤ 4 | 默认 256×256×128 / ns=3；M=1 不满足 exact → 走非融合 gate/up + silu_mul + down |
| decode | 4 < M ≤ 64 | `gu_bn = 2·_one_wave_bn(ffn)`（gate/up N tile 拆分填满 28 核一波）；`bn_acc<128` 时 `gu_bk=_decode_bk(...)`、`gu_ns=2`；round6 新增 `down_bn=_decode_down_bn(hidden)` |
| prefill | M ≥ 128 | 默认 256×256×128 / ns=3（融合 gate/up 面板 N=128，down N=256） |

6. **持久化 round-robin grid（round 4/R6）**：`PERSIST_CORES=28`；当 `tiles > 28` 时 `grid=28`，
   block `bid` 轮转 `pid = bid + w·28`，且 L1/L0C/epilogue buffer 声明在 task 循环外，
   把每 tile 固定开销（~2.9 µs）摊成每 block 一次并消除波间 dispatch 空洞；仅 unsplit 路径启用。
7. **关键常量**：`TUNED_BLOCK_M=256`、`TUNED_BLOCK_N=256`、`TUNED_BLOCK_K=128`、`TUNED_NUM_STAGES=3`、
   `TUNED_SPLIT_K=1`、`PERSIST_CORES=28`、`VL=64`、`SFU="ftz_true"`、`UB_BYTES=253952`、`L1=512 KiB`、`L0C=256 KiB`。
8. **精度入口**：`python SharedExpertMLPFwdOp.py --level L0|L1|L2|boundary|all`（round 5/6 均跑过 `--level all` → `[PRECISION_PASS]`）。

---

## 3. 调优之路（按轮次，全部真实实测后才判定）

> 命名说明：kernel 注释里把改动编号为 R1–R6；外部文档/opt_log 按轮次称 Round 1–6。
> 对应关系：R1 tile+融合 epilogue、R2 SFU、Round 3/R5(注释) 区域配置分派、Round 4/R6(注释) persistent grid、Round 5 L2 `WBH_FV`、Round 6 down N-tile。

### 3.1 已采纳进度表

| 阶段 | 改动 | 关键效果（实测） | 机制 |
|---|---|---|---|
| 起始（Stage 3 迁移版） | 128×256×64 tile、非融合激活 | 512 2147 µs（MFU 50.02%）、4096 1879 µs、32×7168 105.8 µs、32×5120 59.9 µs、1× 723 µs | — |
| Round 1 | tile **256×256×128, ns=3** + **融合 gate/up epilogue** | 512 2147 → **1203 µs**；`block_k 64→128` 使单核 MTE2 有效带宽 70→105 GB/s；`block_m 128→256` 使 AI 85.3→128 FLOP/B（L0C 上限） | 消除 L1-fill bound；去掉中间 `[T,2S]` 与独立激活 launch |
| Round 2 | **SFU epilogue**（`T.simd.vexp/vdiv`，`ftz_true`） | 512 1203 → **1176 µs**（MFU 91.3%）；gate/up epilogue ~27 → ~2 µs/block-window | 裸 SFU 替代精确 exp/div 库序列 |
| Round 3 | **M 区域分派**（decode 区：gate/up N tile 12→24 blocks + K 步长 128→512） | glm45-t32 40.20 → **36.70 µs**（MBU 74.8 → 82.0%）；4 个 decode-band case −27~−46% vs Stage 3 | decode `mt=1` 权重流式读，拆 N tile 提高 resident stream 数，仍保持 `n//bn ≤ 28`（不跨波） |
| Round 4 | **持久化 round-robin grid**（buffer 提到 task 循环外；tiles>28 时 `grid=28`, `pid=bid+w·28`） | 4096 1116.8 → **1057.5 µs**（MFU 85.5→90.3%）；512 1176.2 → **1135.3 µs**（MFU 91.3→94.6%）；护栏 1× −0.18%、t32 噪声内、glm45 −1.23% | 摊薄每 tile 固定开销、跨 tile 重叠 fill / GEMM / fixpipe drain |
| Round 5（12-28，本地无锁频） | **down GEMM fixpipe C store 加 `l2_cache_ctrl="WBH_FV"`**（复用 Hadamard/RoPE/MLAKVCacheWrite/PagedKVCacheWrite 经验） | 交替 A/B 3 轮×2 rep 中位：4096 1051.13 → **1041.95 µs**（MFU 90.81→91.61%）；512 1136.46 → **1134.61**（94.49→94.65%）；t32-bf16 65.25→64.80、fp16 65.15→65.04、t1 531.32→530.99、glm45 36.41→36.62（+0.57% 噪声带内） | 写回被 128 MiB L2 吸收；仅大输出（7–59 MB）受益，加在 gate/up `dual_copy` OUT 无收益（t4096 1050.53） |
| Round 6（12-28，MBU 专项） | **decode 区 down GEMM N-tile 自动填满单波** `_decode_down_bn(hidden)`（keep `ceil(n/bn)≤28` 的最小 16 倍数；glm45 `hidden=5120` → `down_bn 256→192`, blocks 20→27） | glm45-t32 交替 A/B：37.106 → **36.374 µs**（−1.97%，MBU 80.58→**82.20%**），down kernel 13.30→12.80 µs；其余 case 配置不变（生成程序一致） | decode down 权重只读一次，20/28 核未填满 → 27/28 核、仍单波 |

### 3.2 已实测否决的方案（保留记录，避免重复）

| 尝试 | 实测结果 | 结论 |
|---|---|---|
| split-K（4 slices + reduce） | 所有 manifest 用例都比单趟慢 | 默认关闭 `TUNED_SPLIT_K=1` |
| gate/up `block_n=64`（2 波） | ds-v3-t32 上 32 blocks 比 16 blocks 慢 24% | 规则 `n//bn ≤ 28` 不越核 |
| tile/stage/block_k 家族（8 候选） | prefill 8 候选均 ±1.5% 噪声内 | 保持 256×256×128 / ns=3 |
| `nsub` 分组 | 噪声内 | 否决 |
| down 的 L0C→UB 暂存 | `dual_copy` 无转 dtype + DMA no-cast 双拒 | 否决 |
| 4096 目标 950 µs / glm45 目标 34 µs | 低于双管/双 launch 地板（986 µs / 37.3 µs） | 不可达，收窄目标 |
| Round 5：权重 `NOTALLOC_KEEP` | t512 1229.64（+8.3%）、t4096 1211.19（+15.4%）回退 | 否决（A/W 被多 M tile 复用） |
| Round 5：激活 A `NOTALLOC_KEEP` | t512 1684.11（+48%）、t4096 1176.89（+12%）、t32-bf16 81.56、glm45 54.80 | 否决 |
| Round 5：gate/up `dual_copy` OUT `WBH_FV` | t4096 1050.53、t512 1135.96、glm45 37.36 | 否决 |
| Round 5：`unit_flag_ctrl=3`（gemm+dual_copy/copy，DeltaNetFwd/GQA 经验） | kernel 运行失败，device error **507014**，无有效 profiling | 否决（多步 K 累加 + 条件 `clear_accum` 不兼容） |
| Round 5：`down_bk`/`down_bn`/`down_ns`/`gu_bk`/`gu_ns` 配置覆盖 | 全部无收益或变差（如 glm45 down_bk=256 36.87 vs 36.73；t32 down_bk=256 66.01） | 否决 |
| Round 6：decode/tiny 权重 `NOTALLOC_KEEP`（仅 `mt==1`） | t32-bf16 65.50→64.64（−1.32%）但 fp16 +0.23%、glm45 +0.09%、t1 0.00%，不一致 | 否决 |
| Round 6：decode `down_ns=2` | t32-bf16 64.27→65.23（+1.5% 回退）、fp16 −0.15% | 否决 |
| Round 6：`down_bk=256`、`down_bn=192+down_bk=256`、glm45 `down_bk=256+ns2` | 36.87 / 37.55 / 36.85 vs base ~36.7，无收益或变差 | 否决 |
| Round 6：kimi-t1 `block_k=256` / `gu_bk+down_bk=256` | 531.87 / 534.01 vs ~531.9，无收益 | 否决 |

---

## 4. 团队经验复用矩阵（所有成员经验逐项筛过）

| 来源（算子/成员） | 被复用的方法 | 本算子实测结果 | 采纳? |
|---|---|---|---|
| Hadamard / RoPE / MLAKVCacheWrite / PagedKVCacheWrite（范方飞 / 王艺华等 L2 系列） | 输出 store `WBH_FV(8)`（写回被 L2 吸收） | 仅 down GEMM C store 5/6 小幅改善；gate/up OUT 无收益 | ✅ 部分（仅 down C store） |
| RoPE / Hadamard / FusedMoEExperts | 输入读 `NOTALLOC_KEEP(4)` | prefill 大幅回退（+8~48%）；decode-only 也不一致 | ❌ |
| DeltaNetFwd / GQA / FP8LightningIndexer | `unit_flag_ctrl=3` | 设备错误 507014 | ❌ |
| 王艺华通用方法论 / perf4 历史 | tile/stage/block_k 扫参、persistent round-robin grid、M-region dispatch、SFU epilogue | 结构项已固化在基线；配置覆盖再测无增益 | 基线已含 |
| FusedMoEFwd / Mamba2 | “输出写回 L2 提示绝不加（会慢 30%+）” | 与 Hadamard/RoPE 相反；本算子按输出规模验证：大输出受益、glm45 小输出 +0.57% 噪声带内 | 按工作集区分 |

（段英军稀疏注意力/3-pass、王义康纯向量量化、李星逐形状库等经验中与本 GEMM+epilogue 结构无关项未强套；
可迁移的“核数对齐/一波填满”思想已用于 Round 3 与 Round 6。）

---

## 5. 最终性能（round 6 快照，本地无锁频口径）

### 5.1 逐 case

| workload | T_op (µs) | MFU | MBU | 瓶颈类型 | 备注 |
|---|---:|---:|---:|---|---|
| kimi-k2-t1 | 531.323 | 0.40% | **93.25%** | MBU（HBM） | 1.49 TB/s（HBM 屋顶 1.5）；3 launch（含 silu_mul 3.5 µs） |
| kimi-k2-t512 | 1135.010 | **94.62%** | 44.46% | MFU（Cube） | 主 case（冻结生产报告 94.59%） |
| ds-v3-t32-bf16 | 65.015 | 11.47% | **85.56%** | MBU | 2 launch；双 launch 地板 63.5–65 µs |
| ds-v3-t32-fp16 | 65.250 | 11.43% | **85.25%** | MBU | 同上 |
| ds-v3-t4096 | 1041.563 | **91.65%** | 12.33% | MFU（Cube） | 尾波 60.3 µs + down 排空 ~20 µs |
| glm45-t32 | 36.374 | 10.98% | **82.20%** | MBU | round6 前 81.65%；仍受双 launch + 27/28 核限制 |

### 5.2 汇总（两种口径都列出）

| 口径 | 数值 |
|---|---:|
| compute 类 2 例算术平均 MFU（round6 快照） | **93.131%**（round4 基线 92.65%，round5 +0.48 pt） |
| 验收主 case MFU（kimi-k2-t512） | **94.615%**（冻结正式报告 94.59%） |
| MBU 受限 4 例算术平均 MBU | **86.564%**（t1 93.25 / t32-bf16 85.56 / t32-fp16 85.25 / glm45 82.20） |
| **全 6 例算术平均 MFU** | **36.757%**（冻结生产报告 36.462%） |
| **全 6 例算术平均 MBU** | **67.175%**（冻结生产报告 66.726%） |

> 重要说明：全 6 例算术平均 MFU 的数学上限约 **40.1%**——4 个访存受限 case 的 roofline MFU 上限仅
> 0.42% / 13.41% / 13.41% / 13.36%（AI 仅 ~1 / 31.7 / 31.7 / 31.6 FLOP/B，远低于平衡点 236.2）。
> 因此“全 6 例平均 MFU ≥ 90%”物理不可达；验收判定使用主 case MFU（达 90%），compute 2 例平均也 ≥90%。

### 5.3 剩余瓶颈（定量）

- **t4096（91.65%）**：剩余约 85 µs = gate/up 尾波 **60.3 µs**（256 tiles / 28 核 = 9.14 → 10 波）+ down 累加器排空约 **20 µs**
  （round5 的 `WBH_FV` 让 down 345.98→339.15 µs）。理论上需 split-K/异构 grid + 双份 epilogue 才能再拿 ~3 pt，但 split-K 已实测更慢。
- **t512（94.62%）**：已靠近 L0C 上限与 L1-fill 平衡点，tile/ns/bk 扫参全在 ±1.5% 噪声内。
- **t32（85.5%）**：声明字节 89 MB / 1.48–1.5 TB/s = 60.3 µs，加双 launch 启动地板 2.7–5.4 µs ⇒ 可达区间 63.5–65 µs；
  当前 65.0 µs 已在地板附近。gate/up 一侧 16 blocks（2048/128），按 `n//bn ≤ 28` 规则无法再拆（bn=64→32 blocks = 2 波，实测慢 24%）。
- **kimi-t1（93.25%）**：792.75 MB / 531.3 µs = 1.49 TB/s，已贴 HBM 屋顶；`block_k=256` 无收益。
- **glm45（82.20%）**：round6 把 down 从 20 → 27 blocks 后 down kernel 13.3→12.8 µs；仍受双 launch 与 gate/up 24 blocks（1536/64，规则上限）约束。

---

## 6. 测量方法、证据与复现

### 6.1 测量协议

- 工具：`msopprof` 单次算子调用捕获，解析每个 launch 的 `Task Duration(us)`；`T_op` = 各 launch 中位之和。
  驱动脚本：`examples/shared_expert_mlp_perf4/perf_opt/harness/{capture.py,launch.py,impls.py}`（perf5/perf6 沿用并改路径）。
- 重复：单点快照每 case 3 rep 取每 launch 中位；小数收益（<1%）用**同会话交替 A/B**（3 轮×2 rep，6 样本中位）。
- 噪声：36–65 µs 小 kernel 单次波动约 ±1–2%（glm45 历史生产报告自身 37.3–40.2 µs，跨 7.9%）；交替 A/B 用于抑制跨时段漂移。
- 未走正式锁频 `ascend950-profiler-locked-v1`（容器无站点 clock-config）；冻结 `perf/perf.json`、`MANIFEST.yaml`、验收报告正式判定均保留 2026-11-30 记录未覆盖。

### 6.2 文件与证据索引

**交付侧（`03-算子交付/SharedExpertMLPFwdOp/`）**
- 生效 kernel 快照：`kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py`（sha `44625cdd…`）
- 历史备份：`kernel/history_version/SharedExpertMLPFwdOp_pre_l2_store.py`（`547ff73b…`，round4 件）、
  `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_downbn.py`（`fd8f4bbd…`，round5 件）
- 来源与哈希：`kernel/SOURCE.md`
- 性能与记录：`perf/opt_log.md`（Round 4 历史 + Round 5/6 全节）、`perf/perf_records.jsonl`（append-only，含 round5/6 final）、
  `perf/local_20261228/round5_store_down_ab.json`、`perf/local_20261228/round6_decode_downbn.json`、
  `perf/perf.json`（冻结正式单次报告）、`perf_opt/优化方法.md`、`验收报告.md`（§6/§7 补充）
- 精度：`precision/result.json`（25/25 passed，worst `rel_err=0.000977`）

**框架侧（`tilelang-mlir-ascend-950/`）**
- Round 4 任务目录：`examples/shared_expert_mlp_perf4/perf_opt/`（含 `opt_log.md` 447 行、harness、perf_records）
- Round 5 任务目录：`examples/shared_expert_mlp_perf5/perf_opt/`（`opt_log.md`、`SharedExpertMLPFwdOp.py`、`cand_*.py`、`results/`、`experiments/`、`perf_records.jsonl` 40 行）
- Round 6 任务目录：`examples/shared_expert_mlp_perf6/perf_opt/`（`opt_log.md`、`SharedExpertMLPFwdOp.py`、`_baseline_r5.py`、`cand_mbu.py`、`cand_wload_dec.py`、`results/summaries/` 42 组、`experiments/`、`perf_records.jsonl` 10 行）
- 复盘/总报告：`examples/shared_expert_mlp/RETROSPECTIVE.md`（Stage 5 + Round 5/6）、`docs/950pr-迁移优化总结报告.md` §3.4
- 运行时生效副本：`examples/TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py`（与交付快照同哈希）

### 6.3 复现命令（round 6 示例）

```bash
cd examples/shared_expert_mlp_perf6
source perf_opt/env.sh
# 交替 A/B（base_r5 vs cand_mbu）
$PY perf_opt/experiments/harness/capture.py \
  --impl $PWD/perf_opt/_baseline_r5.py --workload glm45-t32 --tag mbu2_base_r1 --repeats 2
$PY perf_opt/experiments/harness/capture.py \
  --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload glm45-t32 --tag mbu2_cand_r1 --repeats 2
# 6 例快照（3 rep）
for w in kimi-k2-t1 kimi-k2-t512 ds-v3-t32-bf16 ds-v3-t32-fp16 ds-v3-t4096 glm45-t32; do
  $PY perf_opt/experiments/harness/capture.py \
    --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload $w --tag round6_final --repeats 3
done
# 精度全等级
$PY perf_opt/SharedExpertMLPFwdOp.py --level all
```

### 6.4 硬件/软件环境

- 设备：Ascend950PR_9579（28 Cube / 56 Vector，128 GiB HBM），单卡 `ASCEND_RT_VISIBLE_DEVICES=0`，`TILEOPS_950PR_CARDS=0`。
- 工具链：CANN 9.2.1 编译 / 9.2.1 runtime，tilelang 0.1.15，torch 2.13.0+cpu + torch_npu 2.13.0rc1（venv-ascend950）。
- 生产报告来源：`20261130_065220_980157_SharedExpertMLPFwdOp`（`prof_mode=msprof`，单次；原始 run.json 与 artifacts 位于
  `examples/TileOPs/reports/tileops/20261130_065220_980157_SharedExpertMLPFwdOp/`）。

---

## 7. 给评审专家的关键结论

1. **正确性/精度**：25/25 官方用例通过，worst rel_err=0.000977（阈值 0.01）；round5/6 改动仅涉及 L2 写提示与 decode N-tile 规则，
   数值路径（fp32 累加 + 边界一次舍入 + SFU silu）不变，`--level all` 全过。
2. **达标情况**：主 case MFU 94.62%（冻结口径 94.59%）≥90%；compute 类 2 例平均 MFU **93.13%**；
   4 个访存受限 case 的 MFU 是 roofline 封顶的（0.42–13.41%），应按 MBU 看：平均 86.56%，其中 kimi-t1 93.25% 已贴 HBM 屋顶。
3. **可复用的方法论贡献**：
   - 融合 gate/up epilogue（双 L0C + `dual_copy` + SimdVF SFU）把 512 从 2147 µs 压到 1176 µs；
   - persistent round-robin grid 把 4096 推到 90.3%（再做 L2 `WBH_FV` 到 91.6%）；
   - M 区域化配置（decode N-tile/宽 K 步长、`_decode_down_bn`）把 decode 小 case 推近双 launch 地板；
   - L2 提示在本算子只有“down 大输出 store `WBH_FV`”有效；读提示、`unit_flag_ctrl=3`、各类配置覆盖均实测否决并留档。
4. **仍开放的问题**：t4096 的尾波（60.3 µs）与 down 排空（~20 µs）需要 split-K 之外的异构调度方案；
   t32/glm45 距双 launch 地板仅 1–2 µs；kimi-t1 的 silu_mul 融合（省 ~3.5 µs）尚未做；
   正式锁频生产报告待复测回填。

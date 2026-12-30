# Mamba2FwdOp

[项目进度](../README.md) · [提交材料 5b9da0b4](https://github.com/Teeeio/advanced_compiler_agent/tree/5b9da0b405f8cdd2c90682378cfd6a3720826c9d/operators/Mamba2FwdOp/submission) · 2026-12-29

[![Mamba2FwdOp · MBU 与用例覆盖](../versions/Mamba2FwdOp/5b9da0b405f8cdd2c90682378cfd6a3720826c9d.svg)](../versions/Mamba2FwdOp/5b9da0b405f8cdd2c90682378cfd6a3720826c9d.svg)

**自动摘录**　本轮　当前默认链（op 专属 mamba2_fwd.py 首次 forward 装门… · 下一步　1) 1.3b 四例 52–59%：90% 目标延迟 145.6µs &lt; scan unique HBM…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 49.538%**，距 90% 目标还差 40.462 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `mamba2-2p7b-init-bfloat16`（39.422%）、`mamba2-2p7b-dt-bias-init-bfloat16`（42.802%）。

**下一步**　1) 1.3b 四例 52–59%：90% 目标延迟 145.6µs < scan unique HBM 契约 X 67.1+Pv 33.55+Y fp32 134.2MB（234.8MB）在 1.6e12 满带宽的 146.8µs，算术不可达；2) 2.7b 四例 39–45%：AIV-vec 利用率 ~94%（nd2nz scatter/vsstb），下一步 T.simd 多块步长 NZ store 或 K-block-major 生产者布局（均需动编译器层）；3) 独占/锁频窗口复测，协议升 locked；4) 补多 seed/非官方 shape 与 bit-exact 固化，再评估 S4。

**提交说明**　当前默认链（op 专属 mamba2_fwd.py 首次 forward 装门，全部默认开）：DIRECT/PIPE/NOY + cumsum_v3 + tri4 scan + BAL/WX2/WXG/WXP/WXP_L1/WXP_BS/L2/L3/CCFUSE/L6/L8/L9/L14/CCFUSE2/CCFUSE2_L2；候选 23 文件（1 ops + 22 mamba 内核），共享 kernels/ascend/__init__.py 无 Mamba2 env 门、未入 candidate。卡 6 官方 verify + ProfilerTimer(3/15/1GiB, development-only-unlocked) 8 例 6 轮，选污染最少轮：正确性 8/8（y/final_states 2/2），8 例等权均值 MBU 49.54%（1.3b 四例 56.39%，2.7b 四例 42.68%），未达 90% ⇒ S3 active。

[本路线历史最佳 49.538%](https://github.com/Teeeio/advanced_compiler_agent/commit/5b9da0b405f8cdd2c90682378cfd6a3720826c9d)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MBU 49.538%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-dt-bias-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0001728 | tileops | 249.863 | 52.458% | -37.542 |
| `mamba2-1p3b-dt-bias-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0003405 | tileops | 223.615 | 59.201% | -30.799 |
| `mamba2-1p3b-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.000168 | tileops | 226.612 | 57.840% | -32.160 |
| `mamba2-1p3b-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | 0.0001418 | tileops | 236.121 | 56.066% | -33.934 |
| `mamba2-2p7b-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001106 | tileops | 96.570 | 43.518% | -46.482 |
| `mamba2-2p7b-dt-bias-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.002343 | tileops | 93.400 | 44.995% | -45.005 |
| `mamba2-2p7b-dt-bias-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001013 | tileops | 102.013 | 42.802% | -47.198 |
| `mamba2-2p7b-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | 0.001228 | tileops | 110.759 | 39.422% | -50.578 |

## 提交者的分析与经验

### Mamba2FwdOp · 优化经验（S3）

### 优化原理

`Mamba2FwdOp` 把 SSD forward 串成五段：cumsum → coupling（C@B 因果掩码）→ chunk_state →
passing（跨 chunk 状态扫描）→ scan。8 个官方 case 分两组：
`mamba2-1p3b-float16`、`mamba2-1p3b-dt-bias-float16`、`mamba2-1p3b-init-float16`、
`mamba2-1p3b-dt-bias-init-float16`（fp16，B=1,S=8192,H=64,P=64,N=128,G=1，32 chunks）与
`mamba2-2p7b-bfloat16`、`mamba2-2p7b-dt-bias-bfloat16`、`mamba2-2p7b-init-bfloat16`、
`mamba2-2p7b-dt-bias-init-bfloat16`（bf16，B=1,S=2048,H=80,P=64,N=128,G=1，8 chunks）。
目标 MBU ≥ 90%。

旧口径（read-flush、5 repeats、分母 1575.4 GB/s）记录 53.09%，按新峰值 1.6e12 换算约
52.3%；本轮官方口径（3/15/1 GiB、1.6e12）提交轮 **49.54%**，6 轮逐例最小中位数折算
53.14%。因此 `stage: optimization`、`status: active`，不是 S4。

两组 case 卡在两种不同的墙：

- **1.3b 四例是 scan 的 unique HBM 契约**：scan 必需读 `x` 67.1 MB、读 `Pv`（prev16）33.55 MB、
  写 `y` fp32 134.2 MB，合计约 **234.8 MB**；而 90% 目标在 1.6e12 下只给
  `209.72 MB / 0.9 = 233.0 MB` 的预算。仅这三项在 100% 带宽下就超出预算
  （234.8 > 233.0），还没算 CB/Cp 的 63×/64× 读放大、dt/A/final_states。所以 90% 对 1.3b 是
  算术死局；本轮实测 52.5–59.2%（跨轮干净中位数约 59.0–59.7%）。
- **2.7b 四例是 AIV-vec 墙**：AIV 向量利用率约 94%，时间被 `nd2nz scatter` / `vsstb` 这类
  向量指令锁住（不是 HBM）。本轮实测 39.4–45.0%（跨轮干净中位数 45.7–48.1%）。

本轮候选是开发树当前默认链（`mamba2_fwd.py` 首次 forward 时装的门，全部默认开；不改
op/call spec，数值顺序与原来一致）：

1. `DIRECT=1` + `PIPE=1` + `NOY=1`：passing 直接产出低精度副本（不再写 fp32 Y），scan 直调
   `scan_fused_tri4`（`SCAN_TRI4=1`，跳过上三角 tile）；`cumsum_v3`（`CUMSUM3=1`、`DALAST=1`）
   三输出直出 `dA_last`，省掉跨步 slice。
2. `BAL=1`：grid 取 28 AIC / 56 AIV 的整数倍；`WX2=1` 2-head 合并 weighted_x（128B→256B
   burst）；`WXG=1` 融合 weighted_x+state_gemm（Xw 留 UB→L1，省 134 MB HBM）；`WXP=1` 融合
   chunk_state+passing（chunk_states 67 MB 不落 HBM）；`WXP_L1=1` 让 bf16 与 initial_states
   也走融合；`WXP_BS=1` 让 3 个 head 共享 B（仅 fp16）。
3. `L2=1`：G=2 scan + 两个 `w_ub` + `MixedKernel(sids=2)`；`L3=1`：blocked-128 coupling
   （含因果 mask），scan 跳对角零块；`CCFUSE=1`：cumsum+coupling 合核；`L6=1`：scan 28 blocks
   单波；`L8=1`：scan staging 双缓冲（含 `L7`）；`L9=1`：x_l1/p_l1 2-version；
   `L14_L2=1`（`M2L14_XL2=M2L14_PVL2=4`）：X(dn2nz)/Pv(nd2nz) 单读 load 用 NOTALLOC_KEEP，
   把 L2 留给 Y 写流；`CCFUSE2=1`：softplus 换 SimdVF；`CCFUSE2_L2=1`：dt_out/dA_cumsum 的
   store 改 0。

这些改动只动 cache 策略、tile/block 映射与 VF 指令，不改算术。开发树记录：所有默认改动
8/8 的 y / final_states sha256 一致（bit-exact）；本轮官方 verify 8/8、每例 2/2 输出全部通过。

### 实测结果

卡 6，正确性走官方 `benchmarks.ascend.runner.benchmark_case`（官方 seed、官方 workload 输入，
`y` 与 `final_states` 两路逐一对照参考实现），计时走官方
`benchmarks.ascend.timing.ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
`mean_device_busy_union_ms`，峰值 1.6e12 B/s 与 378.4704e12 FLOP/s）。站点 guard 只认设备 0、
本机没有锁频配置，协议如实记为 `development-only-unlocked`。共 6 轮、8 例 × 15 样本全部保留，
没有删除任何样本：

| 轮次 | run-dir | 均值 MBU | 尖峰样本数 | 整窗变慢的 case 数 |
|---|---|---:|---:|---:|
| 1 | `mamba2-20261226-card6-r1` | 40.51% | 23 | 1 |
| 2 | `mamba2-20261226-card6-r2` | 44.02% | 8 | 2 |
| 3 | `mamba2-20261226-card6-r3` | 46.63% | 1 | 3 |
| 4 | `mamba2-20261226-card6-r4` | 44.07% | 3 | 2 |
| 5 | `mamba2-20261226-card6-r5` | 46.00% | 4 | 1 |
| 6 | `mamba2-20261226-card6-r6` **（采用）** | **49.54%** | **2** | **1** |

选轮规则：按污染计数（尖峰样本 >1.5×本 case 中位数 + case 中位数 >1.1×跨轮最小中位数），
不按均值挑。第 3 轮尖峰最少（1）但有 3 个 case 整窗变慢（均值 46.63%）；第 6 轮 2 个尖峰 +
1 个整窗变慢 case，且均值为 6 轮最高，故采用。

第 6 轮逐例（8/8 `measured`，正确性 `checked_outputs = total_outputs = 2`）：

| case | latency_ms | MBU | MFU | max_abs_err |
|---|---:|---:|---:|---:|
| `mamba2-1p3b-dt-bias-float16` | 0.249863 | 52.4576% | 27.6121% | 1.73e-4 |
| `mamba2-1p3b-dt-bias-init-float16` | 0.223615 | 59.2014% | 30.8533% | 3.40e-4 |
| `mamba2-1p3b-float16` | 0.226612 | 57.8398% | 30.4446% | 1.68e-4 |
| `mamba2-1p3b-init-float16` | 0.236121 | 56.0658% | 29.2186% | 1.42e-4 |
| `mamba2-2p7b-bfloat16` | 0.096570 | 43.5180% | 22.2797% | 1.11e-3 |
| `mamba2-2p7b-dt-bias-bfloat16` | 0.093400 | 44.9950% | 23.0362% | 2.34e-3 |
| `mamba2-2p7b-dt-bias-init-bfloat16` | 0.102013 | 42.8023% | 21.0913% | 1.01e-3 |
| `mamba2-2p7b-init-bfloat16` | 0.110759 | 39.4223% | 19.4255% | 1.23e-3 |

分组均值：1.3b 四例 **56.39%**、2.7b 四例 **42.68%**；**8 例等权均值 49.54%**（MFU 19.4–30.9%，
本算子以 MBU 判分）。6 轮逐例最小中位数折算的均值是 53.14%（仅作噪声诊断，不用于计分）：
干净值约 1.3b 59.0–59.7%、2.7b 45.7–48.1%。

实际选中的 builder（来自第 6 轮日志）：1.3b 四例
`ccfuse2(...dtype=float16,heads=64,chunks=32)` + `wxpbs(...chunk-outer B-shared fused
chunk_state+passing)`；2.7b 四例 `ccfuse2(...dtype=bfloat16,heads=80,chunks=8)` +
`wxpl1(...fused chunk_state+passing dtype=bfloat16, has_init=False/True)`；scan 走 L8 路由
（`l8 routed: scan L8 all-buffers-pipelined`）并安装 L9；`[m2l14] installed: X/Pv/Y l2 = 4/4/0`；
`[m2ccf2l2] installed: dt_out/dA_cumsum store l2 mode 0`。

正确性与补充验证：

- 官方 verify 8/8，`max_abs_err` 1.42e-4–2.34e-3，`y` / `final_states` 两路全部 checked；
- `pytest tests/ops/test_mamba2_ascend.py tests/ops/test_mamba2_ascend_init_states.py -q
  --tileops-device npu`（进程内先 `import tileops.ascend`）：**11 passed**（卡 6，376.90 s，
  log `work/submit/logs/mamba2-pytest-npu-card6.log`；本机 venv 未安装 tileops distribution，
  不先 import 会报 `known targets: []`，默认 device 还是 cuda）；
- 每轮 `sources.json` 前后一致，`source_changed=false`；源指纹
  `source_sha256=e01a398de3b245863d21f98194f8e4043dd859170c0601d24a7b507d15dabf61`；
  候选指纹 `candidate_sha256=85202d9a4a4ed11bb23f018322159d094174982d93f0fa369c7d467588134232`；
  结果指纹 `results_sha256=5290c2f7cda6d268428e2d3ebae8e939a13f913ba6d996119076760be9b6a7b0`。

### 局限与回退

- **S3，不是 S4**：8 例均值 49.54%（干净折算 53.14%）< 90%，且不是调参不足：
  - 1.3b 的 90% 目标延迟 = `209.72 MB / (0.9 × 1.6e12) = 145.6 µs`，而 scan 必需 unique HBM
    契约 `X 67.1 + Pv 33.55 + Y fp32 134.2 = 234.8 MB` 在 1.6e12 满带宽下就要 146.8 µs，
    已经超预算；实测约 222 µs（59%）剩下的差距来自 CB/Cp 读放大、AIV/发射开销与两遍 x。
    90% 在算术上不可达，不应靠虚增 declared_bytes 换均值。
  - 2.7b 的 AIV-vec 利用率约 94%，时间由 `nd2nz scatter` / `vsstb` 决定；除非改向量 store
    形态 / 生产者布局，否则 MBU 上界约 45–48%。
- **噪声**：卡 6 是共享主机，6 轮均值在 40.51–49.54% 间；中段会出现整窗变慢（第 6 轮
  `mamba2-2p7b-init-bfloat16` 中位数 113.6 µs vs 跨轮最小 91.9 µs；第 4 轮
  `mamba2-1p3b-dt-bias-float16` 中位数 842.8 µs）。没有锁频/独占，未删样本，未把协议写成 locked。
- **激活门与候选边界**：默认链的 env 缺省、22 个 kernel 的 import 与 `install()` 全在 op 专属的
  `src/tileops/ops/mamba/mamba2_fwd.py`（在 candidate 内）。共享
  `src/tileops/kernels/ascend/__init__.py`（sha256
  `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`）**不含** Mamba2 env 门，
  未放进 candidate（它同时门控其他算子，属公共改动），sha 已记入
  `environment.json.implementation_modules`。把 candidate 的 23 个文件放回对应源码路径即可复现
  默认链；只 import 候选文件而不替换 ops 文件时，`TILEOPS_MAMBA2_*` 门不会自动设置。
- **门依赖**：全部默认开，无需额外 export。回退开关（逐级）：
  `TILEOPS_MAMBA2_L14_L2=0` → L9 → `L8=0` → `L6=0`；`TILEOPS_MAMBA2_CCFUSE2_L2=0` →
  `CCFUSE2=0` → `CCFUSE=0`；`TILEOPS_MAMBA2_WXP_BS=0` → `WXP_L1=0` → `WXP=0` → `WXG=0` →
  `WX2=0`；`TILEOPS_MAMBA2_L2=0`、`L3=0`、`BAL=0`、`DIRECT=0`。默认关：`TILEOPS_MAMBA2_U4`、
  `TILEOPS_MAMBA2_SCAN_G2`。`chunks_g2w_l7.py`、`chunks_coupling_blocked*.py` 是
  `l8/l9/l14/l3b.install()` 在 forward 期才 import 的依赖，必须在候选内。
- **覆盖边界**：只测 8 个官方 shape；多 seed、非官方 chunk/head/width 未做官方 verify；
  bit-exact 8/8 是开发树历史记录（本轮没有重跑 baseline 对拍），本轮官方 verify 8/8 已覆盖数值。
  `pytest` 需先 `import tileops.ascend` 并传 `--tileops-device npu`。
- **历史负结果（不在候选内、默认关，勿重复）**：G=2 单 w_ub +27 µs；CB 常驻 UB 超预算；
  bm=64 换 CB 常驻 +145 µs；深流水仅回收 2.9 µs；passing→scan 融合因 grid 串行 +105 µs 不成立；
  三小算子合核 +4.7 µs；`ftz_true` 数值不等；eager Cast 仅 ~0.25pp；`load=6`（NOTALLOC_DROP）会
  破坏输入张量，禁止使用。

### 下一步

1. **2.7b 的 AIV-vec 墙（主攻）**：`T.simd` 多块步长 NZ store 或让生产者按 K-block-major 布局写，
   减少 `nd2nz scatter` / `vsstb` 的向量时间；两条都要动编译器层，先在 2.7b 单 case 上用段表
   （AIV/MTE/vec）验证 AIV 从 94% 下降，再跑 8 例。
2. **1.3b 不再为 90% 投 tile 调参**：90% 被 unique HBM 契约否决；向维护者申请 1.3b 组的结构性
   豁免，或保持 S3 记录（不虚增 declared_bytes）。
3. **锁频窗口**：争取独占/可锁频窗口，用同一驱动复测 8 例并做默认 vs 交付版 A/B/A，把协议从
   `development-only-unlocked` 升到 `ascend950-profiler-locked-v1`；当前 6 轮噪声
   （40.51–49.54%）需要压掉。
4. **覆盖面**：补多 seed 与非官方 shape 的官方 verify；若编译器层改动落地，重跑 8 例 + 2.7b
   段表后再评估是否具备 S4 条件。

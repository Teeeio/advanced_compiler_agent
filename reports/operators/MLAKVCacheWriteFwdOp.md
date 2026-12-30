# MLAKVCacheWriteFwdOp

[项目进度](../README.md) · [提交材料 f7165f98](https://github.com/Teeeio/advanced_compiler_agent/tree/f7165f98d4e8b6d3ff5897ba7f732b24c7ab6d54/operators/MLAKVCacheWriteFwdOp/submission) · 2026-12-29

[![MLAKVCacheWriteFwdOp · MBU 与用例覆盖](../versions/MLAKVCacheWriteFwdOp/f7165f98d4e8b6d3ff5897ba7f732b24c7ab6d54.svg)](../versions/MLAKVCacheWriteFwdOp/f7165f98d4e8b6d3ff5897ba7f732b24c7ab6d54.svg)

**自动摘录**　本轮　默认链 7 文件：base（store_l2=8/balanced/store=both）+ FP8 SimdVF… · 下一步　1) 锁频/独占窗口复测 R3（可归因约 +0.18pp）；2) fp8-rope 剩余 ~6.2µs…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 6 例，正确性通过 6 例。

**平均 MBU 60.187%**，距 90% 目标还差 29.813 个百分点。

已测 6 例中，2 例的 MBU 达到 90%。最低的两例依次为 `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16`（0.329%）、`ds-v3-decode-bfloat16-bfloat16`（3.780%）。

**下一步**　1) 锁频/独占窗口复测 R3（可归因约 +0.18pp）；2) fp8-rope 剩余 ~6.2µs 地板 + rope/quant 融合（需 lane shuffle 指令）；3) PR #51 后官方 runner 重跑 6/6；4) 共享 SIMD/FASTDIV 门单独评审；5) 把 mlaexact+r3 合入 fastdiv、去旧快除镜像；6) decode/kimi/odd 发射地板 2.3–2.5µs 不可再压，S4 需改门槛/豁免小例。

**提交说明**　默认链 7 文件：base（store_l2=8/balanced/store=both）+ FP8 SimdVF + 快除回退 + Markstein 0-ULP 除法 + R3 子类（只对 Markstein 开 VERS=2；门 TILEOPS_MLA_FP8_MLAEXACT / _R3 默认开，共享 __init__ 未动）。第 4 轮重测采用 R3：卡 4 官方 3/15/1GiB 6 例 2 轮 r1 60.1867%（采用）、r2 60.1658%，均 passed=6、source_changed=false、0 个 >2×；6/6 正确（1/1，max_abs_err=0）。fp8-rope 12.192→11.861 µs（37.96→39.02%）。未达 90%，按协议交 S3。

[本路线历史最佳 60.187%](https://github.com/Teeeio/advanced_compiler_agent/commit/f7165f98d4e8b6d3ff5897ba7f732b24c7ab6d54)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 4/4 · MBU 88.799%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-bfloat16-bfloat16` | fuse_rope=False · k_pe 64×64 bfloat16 · kv_c 64×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · rope_layout=neox · slot_mapping 64 int64 | 0 | tileops | 2.447 | 3.780% | -86.220 |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | cos_sin_cache 163840×64 float32 · fuse_rope=True · k_pe 4096×64 bfloat16 · kv_c 4096×512 bfloat16 · kv_cache 2048×64×576 float8_e4m3fn · positions 4096 int64 · rope_layout=interleaved · scale 1 float32 · slot_mapping 4096 int64 | 0 | tileops | 11.861 | 39.024% | -50.976 |
| `ds-v3-prefill-bfloat16-bfloat16` | fuse_rope=False · k_pe 16384×64 bfloat16 · kv_c 16384×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · rope_layout=neox · slot_mapping 16384 int64 | 0 | tileops | 15.062 | 157.185% | +67.185 |
| `ds-v3-prefill-float16-float16` | fuse_rope=False · k_pe 16384×64 float16 · kv_c 16384×512 float16 · kv_cache 2048×64×576 float16 · rope_layout=neox · slot_mapping 16384 int64 | 0 | tileops | 15.254 | 155.206% | +65.206 |

### Kimi K2 · 性能已测 1/1 · MBU 5.596%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | cos_sin_cache 131072×64 bfloat16 · fuse_rope=True · k_pe 128×64 bfloat16 · kv_c 128×512 bfloat16 · kv_cache 2048×64×576 bfloat16 · positions 128 int64 · rope_layout=interleaved · slot_mapping 128 int64 | 0 | tileops | 3.500 | 5.596% | -84.404 |

### 通用场景 · 性能已测 1/1 · MBU 0.329%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | cos_sin_cache 64×64 float16 · fuse_rope=True · k_pe 7×64 float16 · kv_c 7×512 float16 · kv_cache 5×7×576 float8_e4m3fn · positions 7 int64 · rope_layout=neox · scale 1 float32 · slot_mapping 7 int64 | 0 | tileops | 2.414 | 0.329% | -89.671 |

## 提交者的分析与经验

### 优化原理

`MLAKVCacheWriteFwdOp` 把每个新 token 的 `[kv_c, k_pe]` 行按 `slot_mapping` 写进 paged MLA latent cache
（`slot_mapping == -1` 跳过；`k_pe` 可在写入时按 `positions` 做 RoPE；FP8 cache 先除以 `scale` 再饱和到 E4M3FN）。
指标是 MBU（`declared_bytes*1e5/(latency*1.6e12)`，目标 90%）。当前 `scripts/stages/cases.json` 有 6 个官方 case：
2 个 prefill（16384 token、37.9 MB 工作集）、1 个 decode（64 token）、1 个 kimi-k2-rope（128 token）、
1 个 `ds-v3-fp8-rope`（4096 token、FP8 cache）和 1 个 `odd-tokens-neox-fp8`（7 token、FP8 cache）。
新仓旧的 `MANIFEST.yaml` 记 `verdict=direct`、MBU 112.83%，那是旧的 4 例/代表 case 口径。

本候选的默认链（7 个文件，见 `candidate/README.md`）组合的优化：

1. **base kernel（16-bit + FP8 通用/非对齐路径）**：一个 block 先把这一步若干 token 的整行 `kv_c`/`k_pe`
   在 UB 里铺好，再按 slot 一次 scatter store 出去，load 不依赖 slot；行地址 32B 对齐时整行走 DMA，否则逐
   lane。默认：写 `store_l2_cache_ctrl=8`（`WBH_FV`，写分配进 L2）、读 4（流式不分配）、token 按 block 均衡
   （`SPLIT=balanced`）、slot/payload 先 stage 再成批存储（`STORE=both`）、16-bit 64 行 / FP8 32 行。
   对 prefill 的 37.9 MB in-place 工作集，写被 150 MB L2 吸收，是两个 prefill MBU >100% 的原因。
2. **FP8 元素级 SimdVF**（`..._fp8_simd.py`，`TILEOPS_MLA_FP8_SIMD=1`，共享 init 默认开）：把商、clamp、
   E4M3FN 编码、NaN code 从多趟 SimtVF 融进一趟 64-lane SimdVF。
3. **旧的 fastdiv 镜像**（`..._fp8_fastdiv.py`，`TILEOPS_MLA_FP8_FASTDIV=1`，共享 init 默认开）：
   `vdiv(ftz_true)` + 每 64 lane 的 `((bits(q)+1) & 0x7FFFC) == 0` 风险判定 + step 级 0-ULP 回退。
   第 2 轮发现它对当前官方数据基本无效：bf16 只有 128 个尾数类，`x/0.75` 的 low20 落在 {0, 0x80000} 的 lane
   占 13.1%，**128/128 个 32-row step 都含风险 lane**，于是 fast 和 exact 两趟**都跑**（约 44 条向量
   指令/chunk）；`TILEOPS_MLA_FP8_FASTDIV=0`（纯 exact）反而与它同速（18.47 vs 18.56 µs）。
4. **第 2 轮新增：Markstein fma 校正的 0-ULP 除法**（`..._fp8_mlaexact.py`；门
   `TILEOPS_MLA_FP8_MLAEXACT` 写在 candidate 的 op 专属 `mla_kv_cache_write.py` 末尾，默认 `1`，
   共享 `kernels/ascend/__init__.py` 未动）。每个 block 只算一次正确舍入倒数 `r = vdiv_0ulp(1, scale)`；
   每个 64-lane chunk 只做 `q0 = RN(x*r)`、`rem = fma(q0, -s, x)`、`q = RN(q0 + rem*r)`，再 clamp/encode/NaN。
   生成码 **17 条/chunk**（原 44 条）。两个修符号/溢出细节：`value==0` 时选 `q0`（`-0.0` 的 FP8 code 0x80
   不丢）；`q` 为 NaN 时（`q0=inf` 的 `inf-inf`）选回 `q0`（Inf 经 clamp 得 ±448）。NaN 输入走原
   `vcmp_ne(value,value)` 的 NaN code 路径。只接 FP8 且 `latent_dim % 64 == rope_dim % 64 == 0` 的调用，
   `preferred_over={ascend, ascend-mla-fp8-simd, ascend-mla-fp8-fastdiv}`。
5. **第 3 轮新增、第 4 轮采用：只对 Markstein 镜像生效的 `VERS=2`**（`..._fp8_mlaexact_r3.py`）：
   复用 `_mla_cache_write_fp8_mlaexact_kernel` 的小子类，只把 staged payload 固定为双缓冲
   （`_VERS=2`；等价于 base 已有的 `TILEOPS_W4_MLA_VERS=2`，但只作用在本镜像上），key
   `ascend-mla-fp8-mlaexact-r3`，`preferred_over={ascend, ascend-mla-fp8-simd, ascend-mla-fp8-fastdiv,
   ascend-mla-fp8-mlaexact}`。
   门 `TILEOPS_MLA_FP8_MLAEXACT_R3` 写在 candidate 的 op 专属 base 文件（import 门）与 r3 模块
   `_enabled()` 两处，默认**都是 `"1"`**；共享 `kernels/ascend/__init__.py` 仍一行未动。4 个非 FP8 case
   仍走 base，两个 FP8 case 路由 r3。第 3 轮同窗 A/B/A（fp8-rope，read-flush 5 reps）：A1 13.135 /
   A1b 12.857 µs → **B1 12.427 µs**（−0.33 µs / −2.6%；B1 五个样本 12.12–12.55 全部低于 A1b 最小值 12.56）；
   r3 但 `VERS=1` 的 F 为 12.760 µs，确认收益来自这一个变量。第 4 轮官方（3/15/1 GiB，candidate
   9ef5589a）两轮 clean：r1 **60.1867%（采用）**、r2 60.1658%；fp8-rope 12.192 → 11.861/11.879 µs
   （−2.7%），MBU 37.96 → 39.02；6 例等权均值从上一提交轮 59.7518% 升到 **60.1867%**（+0.435 pp；其中
   约 +0.18 pp 可归因于 fp8-rope，其余为未改路径的窗口波动）。
6. **未启用的负结果**：`..._fp8_rope2d.py`（`TILEOPS_MLA_FP8_ROPE2D` 默认 0）把 cos/sin gather 改成
   staged positions + 2D run DMA，源码 docstring 记录旧口径下更慢，默认仍关闭、不入 candidate；第 3 轮
   的 `codes`+`cos_sin` 也 version（+0.58 µs）、rows=16（12.96 µs）、rows=64（13.38 µs，且加版本直接超
   UB）、quant 17→13 条（违反 NaN/负 scale ±0.0 契约）、gather 批量化（12-21 rope2d 记录）全部未采用。

第 2 轮分段消融（卡 4，官方同一 case，1 warmup + 3 次 1 GiB flush，探针 kernel）给出 fastdiv 镜像的构成：
完整体 18.40 µs；去 quant 6.77；去 exact 回退 10.77；去 rope 16.00；去 store 16.23；只留 load 6.19。
即 quant 约 11.6 µs（63%）、exact 回退 7.6 µs、rope（gather + SimtVF）2.4 µs、store 2.2 µs、
发射 + 三步 load 地板 6.2 µs。替换后 fp8-rope 新镜像在同窗 A/B/A 中 19.12 → **12.99** → 19.42 µs（1.49×）。
r3 之后剩余预算：quant 约 4.5–5 µs、rope（4096 次 256 B gather + SimtVF）约 2.4 µs、store 约 2.2 µs、
发射 + load 地板约 6.2 µs（`VERS=2` 已在 r3 默认）。

第 2 轮新镜像的正确性依据：

- CPU 穷举：全部 65536 个 bf16 位型与全部 65536 个 fp16 位型 × scale {0.75,1.0,0.3,1.3,3.0,0.03125,7.0}，
  与 torch 的 float32 除法再 clamp+fp8 转换对比，**只有 -0.0 一个位型不同**（已按上述 `value==0` 选择修好）；
- kernel 逐字节：两个官方 FP8 case 新镜像 = 纯 exact（simd）= 旧 fastdiv（`bytes=0`）；合成用例覆盖
  `-0.0 / NaN / ±Inf / 448*scale / 500*scale / ±3e38 / 2^-133`、bf16/fp16、neox/interleaved、
  cos/sin fp32/fp16/bf16、no-rope、tokens=3/137/1000、scale∈{0.75,1.0,3.0,0.3,1.3,0.03125,32.0,-0.75}，
  全部与 exact 逐字节相同。（附带发现：旧 fastdiv 在 scale=1.3 时与 exact 差 330 bytes，是旧镜像漏判；
  新镜像与 exact 一致。）
- 官方 verify 6/6、两轮全 measured、`max_abs_err=0.0`。

第 3 轮 r3 的正确性依据（卡 5）：

- 实验版 `check_r3.py`：官方 2 个 FP8 case 与 simd/mlaexact 逐字节 `bytes=0`；合成（补齐有符号 NaN 位型、
  ±0.0、±Inf、448/500×scale、±3e38、2^-133、scale −0.75、tokens 3/137/1000、neox/interleaved、
  cos/sin f32/f16/bf16、no-rope）全部 `bytes=0`；
- 最终子类 `check_final.py`（gate=1）**ALL_OK**：官方 2 个 FP8 case 与 mlaexact/simd 逐字节一致
  （`r3 bytes=0`）、路由 `AscendMLAKVCacheWriteFp8MlaExactR3Kernel`；4 个非 FP8 case 路由仍是 base；
  日志 `work/fp8rope-1228/check_final.log`。
- r3 只新增 VERS 常量与一条子类路由，未重跑 pytest（第 2 轮 pytest 记录见下）；官方 verify + 合成对拍覆盖。

### 实测结果

环境：`TileOPs-ascend950`（HEAD `2362d1e9…`）工作树、venv-py3129、Python 3.12.9、torch 2.13.0+cpu、
torch_npu 2.13.0.rc1、tilelang 0.1.15、CANN/驱动 9.2.0/26.2.rc1、Ascend950PR_9579，**仅用卡 4**
（`ASCEND_RT_VISIBLE_DEVICES=4`）。测量用官方 `benchmarks.ascend.runner.benchmark_case`（官方
seed/workload 输入、`workloads.numerics.verify`）和官方 `ProfilerTimer`（预 3/采 15/1 GiB flush、ffts
并集）。站点 guard 只认设备 0、本机无锁频，所以 protocol 如实写 `development-only-unlocked`。
6 例全部 `measured`，每例 1/1 输出，`max_abs_err = 0.0`。

第 4 轮官方协议轮（candidate `9ef5589a`，卡 4，`work/fp8rope-1228/r4-official/`；跑前 `npu-smi` 确认卡 4/5/6
无进程，1 分钟 load 31.6→29.7，5/15 分钟均值 40.8/47.1 仍在回落；无其它 agent 测卡 4）：

| 轮 | 目录 | 6 例均值 MBU | >2×中位数样本 | 说明 |
|---|---|---:|---:|---|
| 采用 | `r4-official/r1` | **60.1867%** | 0 | 干净；passed=6、source_changed=false；worst max/median 1.35 |
| — | `r4-official/r2` | 60.1658% | 0 | 干净；passed=6、source_changed=false；worst max/median 1.58 |

两轮相差 0.021 pp；两轮都 6/6 `max_abs_err=0.0`。采用轮 r1 逐例：

| case | latency_ms | MBU | 判读 |
|---|---:|---:|---|
| `ds-v3-decode-bfloat16-bfloat16` | 0.002447 | 3.7797% | 64 token、148 KB；发射/固定开销主导 |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 0.011861 | 39.0240% | 4096 token、FP8；第 2 轮 12.192 µs/37.9629% → r3 11.861 µs/39.0240%（−2.7%） |
| `ds-v3-prefill-bfloat16-bfloat16` | 0.015062 | 157.1849% | 16384 token、37.9 MB；写被 L2 吸收 |
| `ds-v3-prefill-float16-float16` | 0.015254 | 155.2058% | 同上，fp16 |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 0.003500 | 5.5961% | 128 token、313 KB；带 interleaved RoPE |
| `odd-tokens-neox-fp8-float16-float8-e4m3fn-float16` | 0.002414 | 0.3294% | 7 token、12.7 KB；发射地板 |

6 例等权均值 **60.1867%**（r2 60.1658%，两轮差 0.021 pp，均 0 个 >2× 尖峰）。相对上一提交轮 r3 的
59.7518% 提升 +0.435 pp：其中 fp8-rope −0.331 µs（−2.7%）单独贡献约 +0.18 pp；其余 5 例路径未改，其
MBU 之和 +1.55（均值 +0.26 pp）是窗口波动，不能算作 r3 的收益。仍低于 90%，按协议交
**S3 optimization**。第 3 轮（2026-12-28 22:xx，卡 5）r1–r6 全被整机 load 95–131 污染：各例慢 30–60%，
均值 41.104–52.279%、部分轮 `source_changed=true`，未采用；数据保留在 `work/fp8rope-1228/official/r1..r6/`。
旧提交轮 `work/submit/runs/mlakv-20261227-1519-card5-r1`、`-1521-card5-r2`、`-1523-card5-r3` 原样保留。

第 2 轮同窗 A/B/A（卡 4，整算子官方 benchmark 路径 ffts、5 repeats、1 GiB **read-flush**、
`work/fp8rope-1227/ab_mlaexact.py`；A1/A2 设 `TILEOPS_MLA_FP8_MLAEXACT=0`，B 默认）：

| case | A1 µs | B µs | A2 µs | 结论 |
|---|---:|---:|---:|---|
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 19.121 | **12.992** | 19.420 | **1.49×** |
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | 2.589 | 2.483 | 2.443 | 小例，噪声 |
| `ds-v3-decode-bfloat16-bfloat16` | 2.971 | 2.907 | 2.893 | 不路由新镜像，噪声 |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 4.168 | 4.218 | 4.180 | 不路由新镜像，噪声 |

所有样本 max/median ≤1.61（<2×，无作废）。路由打印：B（默认）两个 FP8 例 →
`ascend-mla-fp8-mlaexact`；A（门=0）→ `ascend-mla-fp8-fastdiv`；其余 4 例两臂均 → `ascend`。
第 3 轮同窗 A/B/A（fp8-rope，`work/fp8rope-1228/ab_r3.py`，read-flush 5 reps，独立 cache）：
A1 13.135、A1b 12.857、**B1 12.427**（r3 VERS=2 only）、F 12.760（r3 VERS=1）、B 13.004（额外
codes+cos_sin version）、G 12.206（quant 17→13，后证伪）、H 13.382（rows=64）、J 12.962（rows=16）。
分段消融与 A/B/A 的同窗绝对值和官方 1 GiB flush 轮差约 5%（read-flush 与 1 GiB flush 口径不同），
判据只看同窗比值。

**FP8 参考在本机的三处 torch_npu 限制与 workaround**（只改本地 `tools-mlakv/measure_operator.py`，
未改开发树/共享文件；与第 2 轮相同）：

1. `ref_program` 的 FP8 scatter 走 aclnnIndexPutImpl，报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`；
2. `verification` 的 `flat_got[rows, latent:]` 走 aclnnIndex 同样报错；
3. `workloads.numerics._unchanged` 的 aclnnIsClose 比较 fp8 cache 也报错。

三条都用 `view(torch.uint8)` 位视图保持逐 bit 相同语义；容差不变，6/6 `max_abs_err=0.0`。
新仓已提交公共修复 PR #51（状态以新仓为准）。补充正确性：第 2 轮新镜像用 CPU 穷举 + kernel 逐字节对拍
（见「优化原理」）；`pytest tests/ops/test_mla_kv_cache_write_ascend.py -q --tileops-device npu`（卡 4）：
**第 2 轮默认门 9 passed in 72.33s、`TILEOPS_MLA_FP8_MLAEXACT=0` 9 passed in 20.70s**
（`work/fp8rope-1227/pytest-mlaexact.log`）；旧镜像的卡 5 记录 `work/submit/logs/mlakv-pytest-card5.log`
仍保留；r3 本轮未重跑 pytest。

### 局限与回退

- **S4 仍不成立（结构性）**：三个小例的 90% 目标延迟是 0.103 / 0.218 / 0.0088 µs，低于本机空 kernel
  发射地板（grid=1 约 0.57 µs、grid=56 约 1.54 µs）。即使两个 prefill 都到读带宽上界（按 declared_bytes
  估算约 199% MBU），仍需 `ds-v3-fp8-rope-…` 到约 132% 才能让 6 例均值到 90%；r3 把它提到 39.02%，
  6 例均值 60.19%，仍只能按 S3 交。
- **fp8-rope 剩余成本**：quant 约 4.5–5 µs；rope（4096 次 256 B cos/sin gather + SimtVF 旋转）
  约 2.4 µs；store 约 2.2 µs；发射 + 三步 load 地板约 6.2 µs（`rows=32` 下 ds-v3 每核 74 token =
  32+32+10 三步）。**第 3 轮把 `TILEOPS_W4_MLA_VERS=2` 只加到 Markstein 镜像上**（同窗 −0.33 µs/−2.6%，
  官方 −2.7%），第 4 轮已采用为默认（r3 子类）。已证负且不进默认：`codes`+`cos_sin` 也 version（+0.58 µs）、
  rows=16（12.96 µs）、rows=64（13.38 µs，且加版本超 UB）、quant 17→13 条（±NaN/负 scale ±0.0 契约
  不成立）、gather 批量化（12-21 rope2d 记录）。decode/kimi/odd 的发射地板约 2.3–2.5 µs，低负载时也
  没有可压空间；其 90% 目标低于空 kernel 地板，S4 需先改门槛/豁免小例。
- **fastdiv 回退镜像的已知缺陷**：scale=1.3 时风险掩码漏判（合成对拍 330 bytes 与 exact 不同）；
  第 2 轮起默认链用 mlaexact，不暴露；两者对官方 6 例（scale=0.75）逐字节相同。
- **协议与噪声**：共享主机、无锁频、无独占。第 3 轮官方 r1–r6 被 load 95–131 污染（本轮已作废重跑）；
  第 4 轮跑前卡 4/5/6 无进程（`npu-smi`），1 分钟 load 31.6→29.7、5/15 分钟均值 40.8/47.1 仍在回落，
  两轮均 clean、逐样本 max/median ≤1.58；r1/r2 均值差 0.021 pp，说明无锁频窗口的轮间波动真实存在，
  建议锁频/独占后复测。第 2 轮 r1 与 r3 均值差 0.13 pp 也印证这一点。
- **回退**：`TILEOPS_MLA_FP8_MLAEXACT_R3=0` → `ascend-mla-fp8-mlaexact`（第 2 轮镜像）；
  `TILEOPS_MLA_FP8_MLAEXACT=0` → `ascend-mla-fp8-fastdiv`；`TILEOPS_MLA_FP8_FASTDIV=0` →
  `ascend-mla-fp8-simd`（纯 exact）；`TILEOPS_MLA_FP8_SIMD=0` → base 的 SimtVF FP8 路径。
  base 的 `STORE_L2=8` 是 prefill 收益来源；`TILEOPS_MLA_FP8_ROPE2D` 保持 0。
- **候选边界**：共享 `kernels/ascend/__init__.py` 的 `TILEOPS_MLA_FP8_SIMD/FASTDIV` 门不随 candidate；
  `TILEOPS_MLA_FP8_MLAEXACT` 与 `TILEOPS_MLA_FP8_MLAEXACT_R3` 两个门在 candidate 的 base 文件（及 r3
  模块的 `_enabled`），默认开；候选共 7 个文件，共享文件一行未动。
- **FP8 verify 的本地桩**：6/6 的通过依赖本地驱动的三条位视图 workaround，容差没有放松；PR #51 落地后
  需用官方 runner 重跑 6/6 复核。
- **未覆盖路径**：官方 6 例没有 `slot_mapping=-1`、非 64 倍数 FP8、非 32B 对齐 scatter 回退、rope2d 变体；
  这些由测试/合成对拍/base refusal 覆盖，但不在本协议 6 例里；r3 只改 VERS 与路由，pytest 未重跑。

### 下一步

1. 采用 r3 后两个 FP8 case 走 r3（Markstein + VERS=2），其余 4 例仍走 base；在锁频/独占窗口复测 6 例，
   确认 +0.435 pp 里可归因的 ~+0.18 pp 可重复。fp8-rope 的 rows/gather/额外 version/quant 微改都已做到负结果，剩下只有
   rope/quant 融合（需先确认可用的 lane shuffle 指令）。
2. 推进公共修复 PR #51（FP8 参考三处 torch_npu 限制）后用官方 runner 重跑 6/6。
3. 共享 `kernels/ascend/__init__.py` 的 `TILEOPS_MLA_FP8_SIMD=1`、`TILEOPS_MLA_FP8_FASTDIV=1` 门单独提
   公共评审；下一轮可把 mlaexact + r3 合入 `..._fp8_fastdiv.py`、去掉旧快除/旧镜像，减少 candidate 文件数。
4. 若评审要求继续追分，decode/kimi/odd 的发射地板（约 2.3–2.5 µs）不可再压；若必须 S4，需要先改 case
   门槛或豁免小例。

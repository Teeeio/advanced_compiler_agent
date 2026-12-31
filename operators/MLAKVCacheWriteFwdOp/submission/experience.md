# MLAKVCacheWriteFwdOp · OpenTileIR 经验

## 优化原理

`MLAKVCacheWriteFwdOp` 把每个新 token 的 `[kv_c, k_pe]` 行按 `slot_mapping` 原地写进 paged MLA
latent cache（`slot == -1` 跳过，其他 cache 行不动）；`k_pe` 可按 `positions` 从
`cos_sin_cache` 取 cos/sin 做 RoPE（neox 或 interleaved）；FP8 E4M3 cache 存
`clamp(x / scale, -448, 448)` 后按 torch RNE 语义转换（保 NaN，±inf/有限溢出饱和到 ±448）。
指标 MBU（`declared_bytes*1e5/(latency*1.6e12)`，目标 90%）。官方 6 例：
`ds-v3-prefill-bfloat16-bfloat16` / `ds-v3-prefill-float16-float16`（16384 token，37.88 MB）、
`ds-v3-decode-bfloat16-bfloat16`（64 token）、`ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32`
（4096 token、interleaved、FP8、cos/sin fp32）、`kimi-k2-rope-bfloat16-bfloat16-bfloat16`
（128 token、interleaved）、`odd-tokens-neox-fp8-float16-float8_e4m3fn-float16`（7 token、neox、FP8）。

本轮按团队路线规则把提交从 AscendNPU-IR 切到 **OpenTileIR**（Triton + OpenTileAS）：原 IR
候选/results/environment 备份在 `runs/backup-mlakv-ir-20261230/`，旧路线 6 例等权均值
**60.19%**（prefill 157.18/155.21%、fp8-rope 39.02%、kimi 5.60%、decode 3.78%、odd 0.33%）
保留作对照；旧路线仍未达 90%，故按规则提交 OpenTileIR 路线。候选 `candidate/` 只有 3 个文件：
`mla_kv_cache_write.py`、`opentile_runner.py`、`README.md`（`opentile_runner.py` 用
`private_inputs(..., 2)` 对 `kv_cache` 做计时窗外私有 copy/reset）。

`mla_kv_cache_write.py` 的实现沿用同团队 `PagedKVCacheWriteFwdOp` OpenTileIR 候选的结构手法：

1. **R token/program**：R 由 N 分档（16-bit 无 rope `N>=1024→32 / 128..1023→8 / 16..127→4 / else 1`；
   FP8 无 rope `N>=1024→16`；rope `N>=1024→16 / N>=128→4 / else 1`）。`R>=8` 拆两个 `R/2`
   半块（A 的转换/写回与 B 的加载/转换重叠）；每半块用一次 2-D DMA 读连续 `[H, 512]`
   （无 rope 时再读 `[H, 64]`）；`multibuffer=False`（多 buffer 组时后端会插 PIPE_ALL）。
2. **逐行写回**：`extract_slice` 取行，在逐行 `slot >= 0` 分支里做两次 1-D store：
   `cache[d:d+512]` 与 `cache[d+512:d+576]`（576 不是 2 的幂，无法拼成单 tile）。
3. **FP8**：`y=x.to(f32)/scale; where(y>448,448,y); where(y<-448,-448,y); to(fp8e4nv)`
   （逐位等价于 torch `clamp→cast`）；rope 先 f32 旋转、一次舍入回输入 dtype、再量化。
4. **Rope**：neox 前后两个连续 32 宽半块按行旋转（官方唯一 neox 例是 N=7，R=1）；
   interleaved 用 3 个小 kernel：`_deinterleave16` 把 `k_pe` 按 uint32 拆成连续 even/odd 缓冲 →
   `_mla_kv_write_fast` 用 2-D 连续半块旋转（cos/sin 一次 2-D gather）并把旋转结果按 `[o1|o2]`
   写 scratch、同时写 kv_c → `_mla_interleave_rope` 按 uint8（FP8 cache）/uint16（16-bit cache）
   读 scratch、打包成 16/32-bit 字、经 cache dtype 视图一次连续写回交织 64 宽行。
5. **通用回退**：DC/PE 非 2 的幂或 `k_pe` 形状不走快速路径时，退回 v0 验证过的单 token masked
   kernel；快速路径要求 DC/PE 为 2 的幂、PE 偶数、`k_pe` 与 `kv_c` 同为 16-bit。

为什么 interleaved 要 3 个 kernel：本后端 `tl.join`/3D reshape 会让 tile-translate 崩溃；
寄存器 bitcast（fp8/bf16→int）会留下 `npu.cast`（`[CCE-C001] … survived NPU-to-CCE conversion`）；
2-D stride-2 的 FP8 store 被后端拒绝（`uncached scalar GM store ... f8E4M3FN`），1-D stride-2
FP8 store 能编译但被标量化；1-D stride-2 读 k_pe 在主 kernel 里让 MTE2 达 63.9 µs（4096 token）。
改为 deinterleave→连续半块旋转/scratch→视图打包写回后，主 kernel 13.9 µs（vec 6.98、scalar 7.11、
MTE2 5.02、MTE3 5.67），deinterleave 3.9 µs、interleave 3.7 µs。v0（1 token/program）6 例均值
4.34% → R 分组 42.6% → 默认 R 扫参 50.7% → 3-kernel 51.9–52.2%。

## 实测结果

环境：950PR 开发环境（Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / Triton 3.6.0 /
TileLang 0.1.15 / CANN 9.2.0，DRIVER 26.2.rc1）；官方 verify + `ProfilerTimer`
（WARMUP=3、REPEATS=15、1 GiB flush、`mean_device_busy_union_ms`；卡 4；协议
`development-only-unlocked`，未锁频）。测前 `npu-smi info`：卡 4 无进程、NPU Util 0、HBM 4%；
每例 15 个样本均无 >1.3×中位数的离群。

官方 **6/6 Verify 通过**（每例 1/1 输出、`max_abs_err=0.0`；rope 例另过
`within_rotation_rounding` 的 f32 旋转/输入 dtype 舍入界校验，无 rope 例为 Exact）；
run `runs/ot-mlakv2-final-verify-20261230a`（复验 `ot-mlakv2-verify6-20261230e`）。
提交实测 run `runs/ot-mlakv2-final-measure-20261230a`（复测 `ot-mlakv2-measure6-20261230d`）：

| case | R | kernels | median µs | mean µs | MBU | IR MBU |
|---|---:|---:|---:|---:|---:|---:|
| `ds-v3-decode-bfloat16-bfloat16` | 4 | 1 | 2.1 | 2.1 | 4.45% | 3.78% |
| `ds-v3-prefill-bfloat16-bfloat16` | 32 | 1 | 16.5 | 16.5 | 143.09% | 157.18% |
| `ds-v3-prefill-float16-float16` | 32 | 1 | 16.2 | 16.4 | 144.20% | 155.21% |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 16 | 3 | 26.8 | 27.1 | 17.07% | 39.02% |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 4 | 3 | 7.6 | 7.8 | 2.50% | 5.60% |
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | 1 | 1 | 2.5 | 2.5 | 0.31% | 0.33% |
| **6 例等权均值** | | | | | **51.94%** | **60.19%** |

MFU 仅在 3 个 rope 例非零（flops 取自 `cases.json`）：fp8-rope 0.0537%、kimi 0.0008%、
odd 0.0010%；其余为 0。R 扫描（单 case 官方 3/15 计时）：prefill N=16384 R=8/16/32/64 →
27.7/19.3/16.2/21.6 µs（R=32 最佳，拆半优于单 32 行 tile 20.3 µs）；decode N=64
R=2/4/8/16 → 2.4/2.125/2.3/2.6 µs（R=4）；fp8-rope R=8/16/32 → 31.3/26.4/28.1 µs（R=16）；
kimi R=2/4/8/16 → 14.9/7.6/9.9/16.3 µs（R=4）。候选指纹
`candidate_sha256=artifact_sha256=06c1bb30b9d261c97ac9d3d530882487f8b30657c7a064b971aad56df1251cf1`，
`results_sha256=2f220cfd019260dc007e7047845085f67b3d0120ca37ba82c6d5ba21a3b76b47`，
`source_sha256=9c71407bbf287e9100c034652e60f8b379c4ad56c6845b8e6d03325bad754aa0`。

## 局限与回退

- 平均 MBU **51.94% 未达 90% 目标**；prefill 两例 143/144%（IR 157/155%）已接近，主要差距在
  `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32`（27.1 µs / 17.07% vs IR 11.9 µs / 39.02%）
  与 `kimi-k2-rope-bfloat16-bfloat16-bfloat16`（7.8 µs / 2.50% vs 3.5 µs / 5.60%）。
- FP8 量化被 OpenTileAS outline 成 64-lane SIMD VF（主 kernel `aiv_vec_time` 6.98 µs）；
  Triton 前端不能触发 SIMT VF（参考候选记录 `compile_mode=simt` 在编译器内部崩溃）。
  叠加 3 个 kernel 的 launch 与逐行标量 slot 循环，fp8-rope 仍差 IR 约 2.3×。
- 小例受启动/发射地板限制：decode 2.1 µs、odd 2.5 µs、kimi 7.8 µs（3 个 kernel）；90% 目标
  延迟对这三个例低于发射地板，S4 结构上不可达。
- interleaved rope 每次调用在 op 内 `torch.empty` 分配 scratch（N=4096 约 0.75 MB）与两个
  `[N, PE/2]` 缓冲；未做跨调用缓存，3 kernel 在 N 很小时有额外 launch 成本。
- 快速路径限定 DC/PE 为 2 的幂且 PE 偶数、`k_pe` 为 16-bit；其他形状走单 token 通用回退
  （正确但慢）。OpenTileAS 需含 `OPENTILE_COMPILER.md` 的小补丁（地址 stride 恢复、1-D tile
  拷贝等；当前 ot-950-dev 已有），本轮未修改/重编译工具链；官方快照的
  `registry.ensure_loaded()` 有无关的 GLAChunkFwdOp 重复注册错误，driver 用 `--no-baseline` 绕过。
- 已试合并/未采用的负结果：`tl.join`+reshape 交织（tile-translate 崩溃）；寄存器 bitcast
  打包（npu.cast 未 lower）；2-D stride-2 FP8 store（被拒）；1-D stride-2 store（标量化慢）；
  R=64 prefill（21.6 µs）、R=32 fp8-rope（28.1 µs）、decode R=2/8/16、kimi R=2/8/16 均更慢；
  prefill 不拆半（20.3 µs）更慢；去掉 cos/sin gather 只省约 15 µs，真正大头的 stride-2 k_pe
  读取已由 deinterleave kernel 解决。

## 下一步

1. 在锁频、独占的 950PR 窗口按官方 3/15 协议复测 6 例（当前为 `development-only-unlocked`）；
2. 若 OpenTileAS/OpenTileIR 暴露可用的 SIMT VF 或低开销 `f32→E4M3` 饱和转换/除法路径，优先
   攻 `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` 与 `kimi-k2-rope-bfloat16-bfloat16-bfloat16`；
3. 576 宽 cache 行争取单次 tile 写入（需要 cat/join 或等效布局能力），或把逐行 slot 地址/分支
   改成可向量化形式，缩小 prefill 与 IR 的 14 µs/16.5 µs 差距；
4. interleaved 3-kernel 在 N 很小时合并或回退单 kernel，降低 kimi 的启动成本；
5. decode/kimi/odd 已近发射地板，S4 门槛（90%）需项目组评估；本轮按 S3 optimization 交接。

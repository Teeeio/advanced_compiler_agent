# MLAKVCacheWriteFwdOp · OpenTileIR 候选（submission/candidate）

路线：**OpenTileIR**（Triton + OpenTileAS）。本目录是 2026-12-30 从 AscendNPU-IR 路线
切换过来的候选（原 IR candidate/results/environment 备份在
`work/newrepo-submission/runs/backup-mlakv-ir-20261230/`）；**未 push、未提 PR**。
原 v0 试点与 v2 工作副本已移出 submission，保留在
`operators/MLAKVCacheWriteFwdOp/{candidate_ot,candidate_ot2}/` 供对照。

## 实现

`mla_kv_cache_write.py` 沿用同团队 PagedKVCacheWriteFwdOp OpenTileIR 候选的结构手法，
覆盖官方 6 例（输出只有原地 `kv_cache`；`private_inputs(..., 2)` 在计时窗口外做私有
copy/reset）：

- **R 个 token/program**：`R>=8` 时拆成两个 `R/2` 半 tile（A 转换/写回与 B 加载/
  转换重叠），`multibuffer=False`。每半 tile 用一次 2-D DMA 读连续 `[H, DC]`（无
  rope 时还有 `[H, PE]`）；`W`/`PE` 为 `tl.constexpr`，便于编译器证明连续。
- **逐行写回**：用 Ascend 扩展的 `triton.language.extra.ascend.extension.extract_slice`
  取行（零开销视图），在逐行 `slot >= 0` 分支里做两次 1-D store：`[0:512]` 与
  `[512:576]`（576 不是 2 的幂，无法拼成一个 tile）。
- **FP8**：`y = x.to(f32) / scale; where(y>448,448,y); where(y<-448,-448,y); to(fp8e4nv)`
  （逐位等价于 torch `clamp→cast`：±inf/有限溢出饱和到 ±448，NaN 保留）；rope 先
  f32 旋转→输入 dtype 一次舍入→再量化。与 PagedKVCacheWrite 候选一致。
- **Rope**：
  - **neox**：`k_pe` 前后两个连续 32 宽半块，按行旋转（官方唯一 neox 例是 7 token，
    R=1）。
  - **interleaved**：3 个小 kernel。原因：本后端 `join/reshape` 不 lower、2-D
    stride-2 的 FP8 store 被拒（`uncached scalar GM store ... f8E4M3FN`）、1-D
    stride-2 的 k_pe load 能过但 MTE2 很慢（4096 token 约 60 µs）：
    1. `_deinterleave16`：把 `k_pe` 按 uint32 读入，拆出每对 16-bit 的偶/奇成员，
       经 uint16 视图写成两个连续 `[N, PE/2]` 缓冲；
    2. `_mla_kv_write_fast`：对两个连续半块做旋转（cos/sin 是 H 行的 2-D gather），
       旋转结果按 `[o1|o2]` 行主序写小 scratch，同时把 kv_c 写进 cache；
    3. `_mla_interleave_rope`：把 scratch 按 uint8（FP8 cache）或 uint16（16-bit
       cache）读入，打包成 16/32-bit 字，经 cache 的 dtype 视图一次连续写回 64 宽
       （正确交织顺序）。
  - 备用地址（scratch、even/odd）由 op 内 `torch.empty` 分配，不改变输入输出契约。
- **通用回退**：DC/PE 非 2 的幂或 N 不整除 R 时退回 v0 验证过的单 token masked kernel；
  R 选择带 UB 保护（`r*(dc+pe)*bytes <= 150000`）。
- **R 默认值**（官方 6 例实测扫参，见下）：16-bit 无 rope `N>=1024→32`、
  `128<=N<1024→8`、`16<=N<128→4`、否则 1；FP8 无 rope `N>=1024→16`；rope
  `N>=1024→16`、`N>=128→4`、否则 1（kimi N=128 用 4）；环境变量
  `OTMLAKV2_R` / `OTMLAKV2_R_FP8` / `OTMLAKV2_R_ROPE` 可覆盖。

## 依赖与加载

- Ascend950PR_9579；CANN 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、
  TileLang 0.1.15；OpenTile 环境 `/home/l00970450/ot-950-dev`（Triton 3.6.0 +
  OpenTileAS/OpenTileConverter）。
- OpenTileAS 已含 `OPENTILE_COMPILER.md`（PagedKVCacheWrite 候选）要求的小补丁
  （地址 stride 恢复、1-D tile 拷贝等；见该文件）。本轮**没有**修改或重编译工具链。
- 把本目录加入 `PYTHONPATH`，由 `tools-mlakv/measure_opentile.py --factory
  opentile_runner:factory --candidate-dir <本目录>` 注入官方 runner。
- `opentile_runner.py` 的 `factory(op_name, case)` 返回 `{"opentile": Implementation}`，
  对第三个输入 `kv_cache` 用 `benchmarks.baselines.private_inputs(..., 2)` 私有 copy +
  reset；`fuse_rope`/`rope_layout` 从 `case.arguments` 取。

## 官方验证（6/6，max_abs_err 全为 0.0）

`benchmarks.ascend.runner.benchmark_case`，官方 reference/seed/输入/容差；
run `runs/ot-mlakv2-final-verify-20261230a`（复验 `runs/ot-mlakv2-verify6-20261230e`；最终代码，含 R=32 prefill / R=4 kimi）：

| case | 输入 → cache | 输出 | 检查 | max_abs_err |
|---|---|---|---:|---:|
| ds-v3-decode-bfloat16-bfloat16 | bf16 → bf16 | cache | 1/1 | 0.0 |
| ds-v3-prefill-bfloat16-bfloat16 | bf16 → bf16 | cache | 1/1 | 0.0 |
| ds-v3-prefill-float16-float16 | fp16 → fp16 | cache | 1/1 | 0.0 |
| ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32 | bf16 → fp8 | cache | 1/1 | 0.0 |
| kimi-k2-rope-bfloat16-bfloat16-bfloat16 | bf16 → bf16 | cache | 1/1 | 0.0 |
| odd-tokens-neox-fp8-float16-float8_e4m3fn-float16 | fp16 → fp8 | cache | 1/1 | 0.0 |

`max_abs_err` 是官方指标；rope 例还会跑 `within_rotation_rounding` 的 f32 旋转/输入
dtype 舍入界检查（与 v0 相同的语义）。

## 性能（3/15/1GiB，development-only-unlocked，卡 4）

run `runs/ot-mlakv2-final-measure-20261230a`（15 次采样，mean 口径；无样本 >1.3×中位数；另一次干净复测 `ot-mlakv2-measure6-20261230d` 均值 52.24%）：

| case | N | R | kernels | median µs | mean µs | MBU | IR MBU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-decode-bfloat16-bfloat16 | 64 | 4 | 1 | 2.1 | 2.1 | 4.45% | 3.78% |
| ds-v3-prefill-bfloat16-bfloat16 | 16384 | 32 | 1 | 16.5 | 16.5 | 143.09% | 157.18% |
| ds-v3-prefill-float16-float16 | 16384 | 32 | 1 | 16.2 | 16.4 | 144.20% | 155.21% |
| ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32 | 4096 | 16 | 3 | 26.8 | 27.1 | 17.07% | 39.02% |
| kimi-k2-rope-bfloat16-bfloat16-bfloat16 | 128 | 4 | 3 | 7.6 | 7.8 | 2.50% | 5.60% |
| odd-tokens-neox-fp8-float16-float8_e4m3fn-float16 | 7 | 1 | 1 | 2.5 | 2.5 | 0.31% | 0.33% |
| **6 例等权均值** | | | | | | **51.94%** | **60.19%** |

- 计时口径：`measure_opentile.py`（`--no-baseline`），官方 `ProfilerTimer`
  （WARMUP=3、REPEATS=15、1 GiB flush、`mean_device_busy_union_ms`）；协议
  `development-only-unlocked`（未锁频，开发口径；非官方提交口径）。
- 与 AscendNPU-IR 备份记录（`runs/backup-mlakv-ir-20261230/results.jsonl`，同 3/15/1GiB 口径、6 例均值
  **60.1867%**）对比：prefill 两例约 143%/144%（IR 157%/155%），decode 4.45% 略高于
  IR 3.78%，fp8-rope 17.07% vs IR 39.02% 仍是主要差距，kimi/odd 为发射地板。
- 扫参：prefill N=16384 R=8/16/32/64 → 27.7/19.3/16.2/21.6 µs（R=32 最佳）；
  decode N=64 R=2/4/8/16 → 2.4/2.125/2.2/2.5 µs（R=4 最佳）；fp8-rope R=8/16/32 →
  31.3/26.4/28.1 µs（R=16 最佳）；kimi R=2/4/8/16 → 14.9/7.6/9.9/16.3 µs（R=4 最佳）。
- 关键中间结果：v0 试点均值为 4.34%；v2 去掉 stride-2 读取 + 2-D 写入 + scratch 交织后
  fp8-rope 从 ~80 µs 降到 ~26.5 µs，均值 42.6% → 50.7% → 51.9–52.2%。

## 限制与已知问题

- **fp8-rope 仍落后 IR**：26.5 µs vs 11.9 µs。profiler：主 kernel 13.9 µs（vec 6.98、
  scalar 7.11、MTE2 5.02、MTE3 5.67）、deinterleave 3.9 µs、interleave 3.7 µs；量化
  被 OpenTileAS outline 成 SIMD VF，且 3 个 kernel 的启动/标量循环开销固定。与
  PagedKVCacheWrite 候选 README 记录的“FP8 转换 outline 为 SIMD VF、无法触发 SIMT VF”
  一致。
- **小例受发射地板限制**：decode/kimi/odd 2.1–7.6 µs（空 kernel + 3 kernel 数的启动
  开销），提升空间有限；IR 的 decode/odd 也就 2.4 µs 量级。
- **interleaved rope 依赖中间 scratch + 3 个 kernel**（`torch.empty`，约 0.75 MB @
  N=4096）；非 interleaved 例仍是 1 个 kernel。scratch 地址由 caching allocator 管理，
  未做跨调用缓存。
- **仅快速路径**：DC/PE 需为 2 的幂且 `PE%2==0`；`k_pe` 需与 kv_c 同 dtype（16-bit）；
  其他形状走单 token 通用回退（正确但慢，v0 已 6/6 验证）。
- **组合子限制**：`tl.join`/3D reshape 会在 tile-translate 崩溃；FP8/bf16→int 的内存
  bitcast 会在 NPU→CCE 转换留下 `npu.cast`；2-D stride-2 FP8 store 被拒。因此
  interleaved 路径用“deinterleave → 2-D 旋转 → 按 uint16/uint32 视图打包写回”绕过，
  没有改工具链。
- 官方 runner 快照的 `registry.ensure_loaded()` 有无关的 `GLAChunkFwdOp` 重复注册
  `BackendError`，`measure_opentile.py --no-baseline` 绕过了它；Oracle/IR 标签未注入。

## 复现（卡 4；driver 只允许 4/5/6）

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev
export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=4
REPO=/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
CAND=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/operators/MLAKVCacheWriteFwdOp/submission/candidate
DRV=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/tools-mlakv/measure_opentile.py
cd "$REPO"
export PYTHONPATH="$CAND:$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1
# verify（6 例）
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python "$DRV" \
  --op MLAKVCacheWriteFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module mla_kv_cache_write --module opentile_runner \
  --run-dir /tmp/ot-mlakv2-verify --verify-only --no-baseline
# measure（去掉 --verify-only；可加 --case-regex）
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python "$DRV" \
  --op MLAKVCacheWriteFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module mla_kv_cache_write --module opentile_runner \
  --run-dir /tmp/ot-mlakv2-measure --no-baseline
```

`PYTHONDONTWRITEBYTECODE=1` 必须（candidate 目录出现 `__pycache__` 会让 driver 报
unsupported candidate file）。

## 本轮记录

- 路线切换：submission/candidate ← 本目录三个文件；submission/results.jsonl 由
  `tools-mlakv/assemble_openTile.py` 从采用 run 生成；environment/submission 同步更新。
- verify：`work/newrepo-submission/runs/ot-mlakv2-final-verify-20261230a/`、`ot-mlakv2-verify6-20261230e/`
- measure（采用）：`work/newrepo-submission/runs/ot-mlakv2-final-measure-20261230a/`（复测：`ot-mlakv2-measure6-20261230d/`）
- 扫参 runs：`ot-mlakv2-r8/r32/r64-prefill-*`、`ot-mlakv2-decode-r*-*`、
  `ot-mlakv2-kimi-r*-*`、`ot-mlakv2-fp8rope-r*-*`、`ot-mlakv2-nosplit-prefill-*`。
- 详细方案/验证/性能/限制/下一步见
  `note-about/2026-12-30-2055-OpenTileIR-MLAKVCacheWrite-v2-6of6-均值51.94.md`。

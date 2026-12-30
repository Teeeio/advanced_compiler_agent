# MLAPagedFwdOp

[项目进度](../README.md) · [提交材料 3ad58024](https://github.com/Teeeio/advanced_compiler_agent/tree/3ad580248d61a2319dcb4274b4534b4050411834/operators/MLAPagedFwdOp/submission) · 2026-12-29

[![MLAPagedFwdOp · MFU 与用例覆盖](../versions/MLAPagedFwdOp/3ad580248d61a2319dcb4274b4534b4050411834.svg)](../versions/MLAPagedFwdOp/3ad580248d61a2319dcb4274b4534b4050411834.svg)

**自动摘录**　本轮　默认链（candidate 10 文件，mla_paged_fused.py 内 setdefault… · 下一步　1) 锁频/独占窗口官方 runner 复测 6 例并把 protocol 升到 locked，同窗做…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 6 例，正确性通过 6 例。

**平均 MFU 39.075%**，距 80% 目标还差 40.925 个百分点。

已测 6 例中，0 例的 MFU 达到 80%。最低的两例依次为 `ds-v3-ragged-bfloat16-bfloat16`（24.204%）、`ds-v3-4k-bfloat16-bfloat16`（41.254%）。

**下一步**　1) 锁频/独占窗口官方 runner 复测 6 例并把 protocol 升到 locked，同窗做 v5fp8sk vs v5fp8 ragged A/B；2) 推共享 FP8 参考修复（MLAPaged ref kv_cache[pages] + numerics._unchanged），合入后去本地两条 uint8 桩；3) 上游：L0B 区域级依赖/别名或 L0C fp16 累加器解锁 M=128，否则 ~40% 为当前编译器上限；4) 共享 kernels/ascend/__init__.py 等由 lead 单独提 PR；5) 若必须 S4，需评审 case 门槛/豁免 ragged 与 8.57% 波次结构。

**提交说明**　默认链（candidate 10 文件，mla_paged_fused.py 内 setdefault TILEOPS_MLA_IMPL=v5fp8sk）：ragged 走 split-KV+combine，其余 5 例走 v5fp8（kimi 核内 fp8 转换）。卡 4 两轮官方 verify + ProfilerTimer(3/15/1GiB, development-only-unlocked)：6/6 正确（每例 o/lse 2/2），采用 r1 均值 MFU 39.08%（逐例 24.20–42.62%），距新仓 MFU≥80 差 2.05×、0/6 达标；旧申报 MBU≥90 为历史口径。旧 3445 拍握手/8.57% 波次经复核：真实 4285 拍/tile=MAC 2400+MTE1 1549+fix/scalar 336 串行+波次取整，需上游 L0B 别名/L0C 解锁。交 S3 optimization/active。

[本路线历史最佳 39.075%](https://github.com/Teeeio/advanced_compiler_agent/commit/3ad580248d61a2319dcb4274b4534b4050411834)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 5/5 · MFU 38.372%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-32k-bfloat16-bfloat16` | block_table 64×512 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 32768×64×576 bfloat16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | 0.0009766 | tileops | 3629.412 | 42.622% | -37.378 |
| `ds-v3-4k-bfloat16-bfloat16` | block_table 64×64 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 4096×64×576 bfloat16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | 0.0009766 | tileops | 468.739 | 41.254% | -38.746 |
| `ds-v3-4k-float16-float16` | block_table 64×64 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 4096×64×576 float16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 float16 · q 64×1×128×576 float16 | 0.0001221 | tileops | 468.631 | 41.264% | -38.736 |
| `ds-v3-mtp-bfloat16-bfloat16` | block_table 32×128 int32 · cache_seqlens 32 int32 · is_causal=True · kv_cache 4096×64×576 bfloat16 · kv_lora_rank=512 · lse 32×2×128 float32 · o 32×2×128×512 bfloat16 · q 32×2×128×576 bfloat16 | 0.0009766 | tileops | 909.514 | 42.519% | -37.481 |
| `ds-v3-ragged-bfloat16-bfloat16` | block_table 8×40 int32 · cache_seqlens 8 int32 · is_causal=True · kv_cache 1024×64×576 bfloat16 · kv_lora_rank=512 · lse 8×1×128 float32 · o 8×1×128×512 bfloat16 · q 8×1×128×576 bfloat16 | 0.01562 | tileops | 33.178 | 24.204% | -55.796 |

### Kimi K2 · 性能已测 1/1 · MFU 42.589%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-fp8-bfloat16-float8_e4m3fn` | block_table 128×256 int32 · cache_seqlens 128 int32 · is_causal=True · kv_cache 32768×64×576 float8_e4m3fn · kv_lora_rank=512 · kv_scale 1 float32 · lse 128×1×64 float32 · o 128×1×64×512 bfloat16 · q 128×1×64×576 bfloat16 | 0.0002441 | tileops | 1816.121 | 42.589% | -37.411 |

## 提交者的分析与经验

### 优化原理

`MLAPagedFwdOp` 是 absorbed-form 的 MLA decode：每个请求的 `S_q` 个 query token 对 paged latent cache
（每行 `kv_c[512] + k_pe[64]`，key 用整行、value 用前 512 列）做因果注意力，返回 `o`（`(B,S_q,H,512)`，
query dtype）与 `lse`（fp32，`(B,S_q,H)`）。当前新仓判定以
`python -B scripts/stages/check.py MLAPagedFwdOp --describe` 为准：**6 个官方 case、指标 MFU、目标 80%**、
协议 3 warmup / 15 repeats / 1 GiB flush、`mfu_peak=378.4704e12`、`mbu_peak=1.6e12`。旧申报的
「MBU 目标 90%」是历史 `MANIFEST.yaml` 口径（4 例/旧 read-flush 分母 1575.4 GB/s），与当前 6 例 MFU 口径
不可直接比较。

当前默认链（见 `candidate/README.md`）：

```
kernels/ascend/__init__.py（共享）
  → kernels/ascend/attention/__init__.py（共享）
    → mla_paged.py（注册 key "ascend"）
      → mla_paged_fused.py  （setdefault TILEOPS_MLA_IMPL="v5fp8sk"）
        → mla_paged_v5_fp8_splitk.py（默认实现；仅 ragged 形状走 split）
          → mla_paged_v5_fp8.py（其余 5 例，16-bit 或核内 fp8）
ops/attention/mla.py → kernels/attention/mla/{__init__,paged,decode,prefill_varlen,prefill_varlen_ws}.py
```

三层已经验证过的优化共同构成当前默认档：

1. **v5 的 gather/consume 分离与 1-tile-lag 流水**（`mla_paged_v5.py` 的 macro body，被 `v5fp8` 继承）。
   每个 task 处理 1 个 query token × 64 heads，稳态循环顺序是
   `fix_score(j+1) → load_score(j+2) → consume_tile(j+1)`：先把下一 tile 的 gather/QK 发出，再消费当前
   tile 的 softmax+PV，使页 gather（GM→L1）并被同一任务后面的 consume 盖住；QK/PV 走 Cube，softmax
   走 SimdVF，fp32 L0C 累加，输出与 row_sum 写回。2026-12-01 旧口径（read-flush/5 repeats）下
   0.5669→0.4713 ms（1.20×），输出逐位相同。
2. **FP8 cache 核内转换（`mla_paged_v5_fp8.py`，默认经 `v5fp8sk` 分派）**。旧路径先
   `kv_cache.to(q.dtype)` 把整个 paged cache（kimi 例：32768×64×576 fp8，读 1.21 GB + 写 2.42 GB =
   3.62 GB）整趟转换，旧口径实测 2.699 ms（median），占 kimi 4.798 ms 的 56%。v5fp8 改为 AIV 侧每页
   64 行 `vld UNPK4_B8 → vcvt fp8→bf16/fp16 → vpack → vsstb` 写进 compact-NZ UB 暂存再 `dual_copy` 到
   L1，`kv_scale` 折进 score/out 两个编译期 fp32 常数；256 个 e4m3 码字与 `.to()` 的转换逐位相等，整路径
   3 组配置与 `.to()` 逐位相同。旧口径 kimi 4.805→1.8145 ms（MFU 16.43→43.50），6 例均值 33.24→37.75%。
3. **ragged 的 split-KV + combine（`mla_paged_v5_fp8_splitk.py`）**。`ds-v3-ragged-bfloat16-bfloat16`
   （B=8、S_q=1、H=128、KV 长度 2500/1/700/1777/2560/300/999/2048、W=40、NP=1024）只有 16 个 task，
   grid=16/28，最长 task 20 个 tile，原 v5fp8 只用 16/28 核且长尾明显（旧口径 62.93 µs、13.02%）。
   splitk 把 20 个 tile 静态切成 7+7+6（16→7+5+4、14→7+7、8→4+4，其余 6/3/1 各 1 段），共 32 段、
   28 核、2 步、每核 ≤7 tile；phase-1 写 fp32 `part_o`/`part_sum`（max-free softmax，partial 纯加法可并），
   combine（22 行×3 块、grid 48、首段 T.copy 直入 acc、DMA‖vec、`vdiv ftz_true`）合并 1–3 段、除 row_sum、
   cast、`lse=log(sum)`。旧口径 ragged 62.93→34.55 µs（13.02→23.72%），combine 7.73→5.40 µs 后
   31.94 µs / 25.75%，6 例均值约 40.15%（表内重算 39.86%）。当前树已把 `TILEOPS_MLA_IMPL` 默认翻成
   `v5fp8sk`；非 ragged 调用在 `for_call`/`forward` 中回落到未改动的 v5fp8。
4. **未翻默认/未入候选的负结果**（保留在开发树，见下「局限与回退」）：QK 独占 stage、换环、L0B 轮转双
   缓冲、3 槽 L1、5/6 槽环、KT=64、row_sum 打包、位宽合并等，全部实测中性或更慢。默认链只加载上面列出的
   10 个文件。

**为什么 MFU 只有 ~40%：旧申报卡点与新证据对齐**。旧申报写「每 tile 3445 拍跨单元握手，DMA 只占
359 拍；tasks=128 恒为 2 的幂，28=4×7 ⇒ 8.57% 波次浪费」。本轮与历史复核的结论：

- **8.57% 波次浪费仍成立**：`ds-v3-4k-*`、`ds-v3-32k-*`、`ds-v3-mtp-*`、`kimi-*` 都是 tasks=128，
  grid=min(28,tasks)=28，steps=ceil(128/28)=5；生成码 `step < 5` 且末波仅 16/28 核有任务，
  128/140=91.43%。要回收它需要 split-KV+combine 或任务映射重写；4k 的收益约 40 µs，而 split-KV+combine
  的代价（旧口径 ≥44 µs）已略大于收益，且不 bit-exact，故不重开。
- **3445 拍不是本 kernel 的骨架**：它来自 `noqk,novec,nopv` 消融（把 6 个 QK mmad、4 个 PV mmad、
  整段 softmax 全删），连 MTE1 的 1549 拍/ tile 也一起删了。2026-12-21 用 `PipeUtilization` 在 4k/32k
  上做的二元拟合给出真实稳态：**每 tile 4285 拍 = MAC 2400.5 + MTE1 1548.7 + fixpipe 167.8 + scalar
  167.8（= 100%，零重叠）**；gather 的 MTE2 只占 busy 55.6%，暴露量实测只有 ~3.4–4%（把 `block_table`
  全钉到 page 0..N 的 L2 驻留实验：0.4736→0.4553 ms，AIC cycles −4.2%）。**因此墙是 MAC+MTE1 的串行
  链（约 3949 拍，92%），不是 DMA**。L0B 64 KB 只能放下单 version 的 `k_l0` 24 KB + `v_l0` 32 KB =
  56 KB，L0A 64 KB 已被 `q_l0/q_l0_b`（2×24 KB）+ `p_l0_a/b`（2×8 KB）顶满；每一条 `l12l0b` 都要等上一次
  mmad 的 WAR ⇒ MTE1 暴露 1549 拍。要让 MTE1 藏进 MAC 需要上游客器做 L0B 区域级依赖/别名；把 chunk 减半
  换双缓冲的历史实测全部更慢（v6 `KC=96` +16%，v8 +7.5–12%，`annotate_buffer_versions` 0.5362 ms）。
- **其它固定成本**：每 kernel 固定 F_total ≈ 22.0k 拍 ≈ 14.6 µs（launch + 5 次 task 切换 ≈2.9 µs/task），
  4k 占 3.1%、32k 占 0.4%。即使 task 固定成本全部重叠，12-21 的乐观上限也只有 38.69%（旧口径）。
- **ragged 的地板**：不 split 时每 task 20 个 KV slice，task 重排无效；head_block 细分/3-page tile/列切分
  的上界都低于 30%（head 拆分不减少每 task 的 20 个 slice，3-page 的 L1 540672 B > 524288 B，4-page
  696320 B）；split-K 的 32 段方案实测 phase-1 29.24 µs，**即使 combine 免费上界也只有 28.0%**，实际
  当前 24.2%（旧口径 25.75%）已接近该上界。这直接决定 6 例均值不可能靠近 80%。

### 实测结果

环境：`TileOPs-ascend950`（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023` + 未提交工作树，`src/` 未改）、
venv-py3129、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、tilelang 0.1.15、CANN 9.2.0、
驱动 26.2.rc1、Ascend950PR_9579；仅用**卡 4**（`ASCEND_RT_VISIBLE_DEVICES=4`）。正确性用官方
`benchmarks.ascend.runner.benchmark_case`（官方 seed/workload 输入 + `workloads.numerics.verify`），计时用
官方 `benchmarks.ascend.timing.ProfilerTimer`（预 3 / 采 15 / 1 GiB flush，`mean_device_busy_union_ms`）。
站点 guard 只认设备 0 且本机无锁频配置，protocol 如实写 `development-only-unlocked`。6/6 全部 `measured`、
每例 2/2 输出（`o`、`lse`）通过；`source_changed=false`。

**采用轮 `mlapaged-20261227-1718-card4-r1`**（两轮全保留、不删样本）：

| case | latency_ms | MFU | MBU（参考） | max_abs_err |
|---|---:|---:|---:|---:|
| `ds-v3-32k-bfloat16-bfloat16` | 3.629412 | **42.6217%** | 41.9129% | 9.765625e-4 |
| `ds-v3-4k-bfloat16-bfloat16` | 0.468739 | **41.2541%** | 42.6497% | 9.765625e-4 |
| `ds-v3-4k-float16-float16` | 0.468631 | **41.2636%** | 42.6595% | 1.220703e-4 |
| `ds-v3-mtp-bfloat16-bfloat16` | 0.909514 | **42.5187%** | 21.9805% | 9.765625e-4 |
| `ds-v3-ragged-bfloat16-bfloat16` | 0.033178 | **24.2038%** | 27.8280% | 0.015625 |
| `kimi-k2-fp8-bfloat16-float8_e4m3fn` | 1.816121 | **42.5888%** | 42.1898% | 2.441406e-4 |

6 例等权均值 **MFU 39.0751%**（目标 80，0/6 达标；4 个大例 41.25–42.62%、ragged 24.20%）。
`results_sha256=68e4956160fd9e6227f421ba35371378db30063cf369e66be8be8622119c7588`。

**两轮与噪声**（全部保存在 `work/submit/runs/`，每轮 6 例 × 15 样本，未删任何样本）：

| 轮 | 目录 | 6 例均值 MFU | >1.5×中位数的样本 | >2×中位数的样本 |
|---|---|---:|---:|---:|
| r1（采用） | `mlapaged-20261227-1718-card4-r1` | **39.0751%** | 0 | 0 |
| r2 | `mlapaged-20261227-1720-card4-r2` | 39.0315% | 0 | 0 |

两轮都没有 >1.5× 中位数的样本，差异 0.044 个百分点，属窗口噪声。r1 的逐样本离散更小：4k-bf16
samples 0.467104–0.473539 ms（median 0.468269，max/median=1.011）、4k-fp16 0.466771–0.471363（1.007）、
32k 3.621608–3.634734（1.002）、mtp 0.907553–0.911757（1.002）、kimi 1.810084–1.850080（1.021）、ragged
0.030852–0.040283（1.269）；r2 的 4k-bf16/4k-fp16 各出现 0.5396/0.5403 ms 的窗口内小尖峰（约 1.15×
median，未到 1.5× 阈值），max/median 分别 1.152/1.151。按「污染最少、再取均值更高」选 r1。stdout 在
`work/submit/logs/mlapaged-run-r{1,2}.log`。

**口径对齐**：旧记录（read-flush / 5 repeats / 370.89 TFLOPS 分母）下，12-21 全量复核为 38.03%，ragged
split-K + combine 后约 40.15%（表内重算 39.86）；本轮新协议分母 378.4704 TFLOPS（比旧分母高 2.0%），
同一 40.15% 折算约 39.35%，与实测 39.08% 量级一致，剩余差异来自官方 1 GiB flush/15 repeats 与 ragged
本轮 33.18 µs（旧 read-flush 31.94 µs）。**不能把旧口径数字直接当本轮结果**；本轮只认上表。

**FP8 参考的本地 workaround（披露）**：本机 torch_npu 的 `aclnnIndex` 与 `aclnnIsClose` 不支持
`float8_e4m3fn`（161002）。`kimi-k2-fp8-bfloat16-float8_e4m3fn` 的官方参考
`MLAPagedWorkload.ref_program` 里 `kv_cache[pages]` 因此失败；`workloads.numerics._unchanged` 的输入保持
检查也会失败。`tools-mlapaged/measure_operator.py` 只对这个算子的 FP8 分支做两条位视图桩：
`kv_cache.view(torch.uint8)[pages].view(torch.float8_e4m3fn)` 取同一批字节再 `.float()`，输入保持用
`torch.equal(tensor.view(torch.uint8), source.view(torch.uint8))`。参考数学、容差（`o`：atol=rtol=eps +
normalized `eps^2/10`；`lse`：atol=2e-4、rtol=1e-6）和 16-bit 路径都未改，开发树/共享文件未改。该披露
同时写在 `environment.json.correctness_note`、`candidate/README.md` 与本节；共享 tree 补上等价 FP8 分支
之前，官方 runner 在同一 venv 上跑 kimi 例仍会复现这两处报错（新仓已有针对
`PagedKVCacheGatherFwdOp` 的同类公共修复 PR #51，但不覆盖本 workload）。

**候选指纹**：`candidate_sha256=af4a9559cebd1c341800351e2965986a8e120bb382355b4b0fcca3f256edd842`；
`environment.json.implementation_modules` 15 项（10 个 candidate 文件 + 5 个共享文件 sha），
`check.py --seal` / 只读 `check.py` / `--preview` 均通过。

### 局限与回退

- **S4 不成立（结构性，非调参不足）**。80% 目标对应的延迟：4k-bf16/4k-fp16 0.2417 ms、32k 1.9336 ms、
  mtp 0.4834 ms、kimi 0.9668 ms、ragged 0.01004 ms；本轮实测分别 0.4687/0.4686/3.6294/0.9095/1.8161/
  0.03318 ms，差 1.88–1.94×（ragged 3.3×），6 例均值差 2.05×。12-21 的 pipe 分解给出的物理账是每 tile
  4285 拍里 MAC 2400 + MTE1 1549 串行占比 92%，MTE1 暴露来自 L0B 64 KB 的单 version（`k_l0` 24 KB +
  `v_l0` 32 KB），L0A 64 KB 也已满；即使把 task 固定成本全部重叠，旧口径上限也只有 38.69%。要把 MTE1
  藏进 MAC 需要上游客器做 L0B 区域级依赖/别名（`_KC=288` 的 L0B 36+32 KB 需别名）、或 L0C 支持 fp16
  累加器解锁 M=128（fp32 下 2×128×256×4=256 KB 已占满整个 L0C，加 score 需 320 KB）。这些都不在本轮
  10 个候选文件内可控。
- **波次 8.57% 与 ragged 地板不可回收**：tasks=128/28 核的末波浪费是整数结构；split-KV+combine 的
  旧口径代价 ≥44 µs 对 4k 的 40 µs 收益没有净利，且破坏 bit-exact。ragged 的 32 段方案已到实测 phase-1
  29.24 µs（旧口径），free-combine 上界 28.0%；当前 24.20% 距离该上界只差 combine 的 5.40 µs 级
  （旧口径）成本，剩余空间约 +1–2 点（6 例均值），仍远低于 80%。
- **已否路线（全部有历史实测，本轮未重复投卡）**：row_sum 8 行打包 `mla_paged_v5_w.py` 逐位可行但
  +15.7%（只删读写反而 +13–15% 的「咬合节拍链」）；QK 独占 stage `mla_paged_v5_qk.py` schema1/2 编译
  infeasible（手写 ping-pong 槽被当同址 WAR，`k_p0/k_p1` 依赖 27→1 d=1 l=133），schema3 +19.6%；
  换环 `mla_paged_v5_ring.py`（`_SLOTS=1` + 编译器版本 2）6/6 逐位 DIFF、+36.7%；v6 双缓冲 `KC=96` +16%；
  v8 +7.5–12%、v9 六相展开因 `MTE1_MTE2` 等 flag-id 高水位 10–15 > 8 溢出而 +20% 且 out 错；L1 第 3 槽
  532480 B > 524288 B（差 8192 B）；KT=64（1 页/tile）净上界 ≤2.8%；位宽合并/行和打包全部负收益；
  gather 67% 的旧论据被 L2 驻留实验证伪（+0.01% 墙不动，AIC cycles −55%）；4830 拍闭合也不成立。
- **协议与噪声**：无锁频、无独占预约、共享主机；两轮都在卡 4 且无 >1.5× 离群，但 r2 已有 1.15× 的
  窗口尖峰，说明轮间波动真实存在。正式评审前应在锁频/独占窗口复测，且用官方 runner（需先解决
  development-only guard 与 FP8 参考两处共享修复）。
- **FP8 验证依赖本地桩**：kimi 例 6/6 通过依赖本地驱动的两条 uint8 位视图桩；容差未放松，但与
  CPU 参考逐 bit 对拍未在正式 runner 上复现。Kimi 的 AIV 已到 vec 46.4% busy（旧口径），若 AIC 变快
  AIV 会先封顶，历史估算 kimi 最多 ~48.1%。
- **候选边界**：共享 `kernels/ascend/__init__.py`、`kernels/ascend/attention/__init__.py`、
  `kernels/attention/__init__.py`、`kernels/attention/call_spec.py`、
  `kernels/ascend/attention/nsa_common.py` 未入 candidate，只记 sha；共享 `kernels/ascend/__init__.py`
  **没有** MLAPaged 门，默认完全来自候选内 `mla_paged_fused.py`（`TILEOPS_MLA_IMPL=v5fp8sk`），故候选不
  依赖共享门的 env 默认值。单应用 candidate 时仍需目标树保留 `call_spec.py`、`nsa_common.py` 与
  `kernels/attention/mla/{decode,prefill_varlen,prefill_varlen_ws}.py` 等 HEAD 原样文件。
- **回退**：`TILEOPS_MLA_IMPL=v5fp8` 回到无 split-K 的 v5fp8（ragged 回到「16 核/20 tile 长尾」，旧口径
  约 13%）；`TILEOPS_MLA_IMPL=v5` 回到 v5（**`mla_paged_v5.py` 不在候选**，需要目标树保留原文件）；
  `TILEOPS_MLA_IMPL=fused` 回到本文件的 fused 基线。`TILEOPS_MLA_SPLITK_FP16P=1`（fp16 partial）是未测
  实验门，默认 0。v5fp8sk 对 ragged 不是 bit-exact：与 v5fp8 的差异为 o `max_abs 4.88e-4`、lse
  `9.54e-7`（12-21 用户已批准容差类改动，官方 workload 容差内通过）；其余 5 例仍走未改动的 v5fp8。

### 下一步

1. 在可锁频/独占窗口用官方 runner 复测 6 例并把 protocol 升到 `ascend950-profiler-locked-v1`；同窗做
   `TILEOPS_MLA_IMPL=v5fp8sk` vs `v5fp8`（ragged）与 kimi 16-bit/fp8 的 A/B/A，把本轮 39.08% 与历史旧口径
   40.15% 的差异定死。
2. 推公共修复：`workloads.attention.mla.MLAPagedWorkload.ref_program` 的 FP8 `kv_cache[pages]` 与
   `workloads.numerics._unchanged` 的 FP8 分支（与 PR #51 的 PagedKVCacheGather 同类）；合入后用官方
   runner 重跑 6/6，去掉本地两条位视图桩，并把验证写回 experience。
3. 上游编译器需求（决定了能否从 ~40% 往 ~55%）：L0B 区域级依赖/别名（`k_l0`||`v_l0`，使 `_KC=288`/双缓冲
   不必减半）+ L0A/L0B 生命周期分析，或 CCE 支持 fp16/bf16 L0C 累加器让 M=128 成立（L0C fp32 下 320 KB >
   256 KB）；其次是 dav-3510 每对 pipe 8 个 flag-id 预算（v9 的六相展开正是撞到它）与 L1 +8 KB（3 个完整
   2-page 槽）。没有这些，当前编译器的实测最好就是 ~40%，80% 不可达。
4. task 固定成本（~14.6 µs、5 次切换）重叠是最乐观能拿的 +0.66 点（旧口径 ≤38.69%），需要 q_l1 双缓冲/
   task 级流水重写；收益小、风险高，除非上游解锁后再做。
5. ragged 若要再压：combine 已到 5.40 µs（旧口径），唯一剩余是 fp16 partial（`TILEOPS_MLA_SPLITK_FP16P=1`，
   未测）或单段直写 bf16，但两者都不 bit-exact 且均值上限仅 +1–2 点；若评审要求 S4，需要先改 case 门槛/
   豁免 ragged 与 8.57% 波次结构，而不是继续调本 kernel。
6. 把 4 个 Ascend 工作树新增文件 + 共享文件（`kernels/ascend/__init__.py` 等）由 lead 按公共改动单独提 PR；
   本包只保留 `operators/MLAPagedFwdOp/submission/`，不 push、不建 fork、不开 PR。

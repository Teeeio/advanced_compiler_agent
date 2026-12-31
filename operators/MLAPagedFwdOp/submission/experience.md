# MLAPagedFwdOp · OpenTileIR 路线经验

## 优化原理

`MLAPagedFwdOp` 是 absorbed-form 的 MLA decode：`q` 形状 `(B,S_q,H,576)`、`kv_cache` 形状
`(NP,64,576)`（每行 `kv_c[512] ‖ k_pe[64]`，key 用整行、value 用前 512 列），`scores = q @ keys^T *
576**-0.5`（fp8 cache 时 keys 再乘 `kv_scale`），query 是请求最后 `S_q` 个位置（`S_q=1` 时因果 mask
恒不屏蔽，mtp `S_q=2` 只屏蔽最后一个 key），输出 `o`（`(B,S_q,H,512)`，query dtype）与
`lse = logsumexp(scores,-1)`（fp32）。官方指标 MFU、目标 80%、6 个 case（4k-bf16/4k-fp16/32k/mtp/
kimi-fp8/ragged）；容差 `o`：`atol=rtol=eps` + normalized `eps^2/10`，`lse`：`atol=2e-4, rtol=1e-6`。

本包按用户指令（未达标算子切 OpenTileIR）改用 **OpenTileIR/Triton** 路线；旧的 AscendNPU-IR 包
（均值 39.0751%）备份在 `runs/backup-mlapaged-ir-20261230/`。实现是 `candidate/mla_paged.py` 的两个
`@triton.jit` 内核 + `candidate/opentile_runner.py`：

- `_mla_paged_kernel`：一个 program 处理 `(b, q_i, 64-head block)`，`grid = B*S_q*H/64`
  （4 个 16 位例与 kimi 为 128 tasks，ragged 16）；按页（64 token）循环，`q`/`k` 按
  256+256+64 切段，QK 用 3 次 `tl.dot`（M=64，K=256/256/64，N=64，fp32 累加），PV 用 2 次
  `tl.dot`（K=64，N=256）。max-free softmax：`p = exp(scale*s)`、`l += sum(p)`、`lse = log(l)`，
  `p` 先舍入到 query dtype 再做 PV。`MASKED` 是 host 侧按 `cache_seqlens % 64` 决定的 constexpr
  （6 例只有 ragged 打开）；`block_table` 下一页页号循环内预取。页缓存读一次同时供 QK/PV 使用。
- `_fp8_dequant_kernel`：kimi 例把整池 fp8 cache 按 uint8 读入、向量算术逐字节转 bf16 并乘
  `kv_scale`（256 码字除 -0.0 符号外与 torch cast 逐位一致），之后复用同一 16 位主内核；
  整池预转换在 kimi 上占 3.65 ms（aiv_vec 0.998），是 12.36% 的直接原因。
- M=64 是 L0C 约束下的选择（M=128 时 o 的 fp32 累加器已占满 256 KB L0C）；QK/PV 列块在
  128/256/512 中实测 256 最优（128 慢 2.2×、512 慢 4%）。
- `candidate/README.md` 记录复现环境、driver（`tools-mlapaged/measure_opentile.py`，复用官方
  `benchmark_case` + `ProfilerTimer`，`--no-baseline`）、全部变体与负结果。

## 实测结果

官方 verify **6/6 通过**（`benchmarks.ascend.runner.benchmark_case` + `workloads.numerics.verify`，
官方 seed/输入/容差；每例 o/lse 2/2 输出）。计时用官方 `ProfilerTimer`（3 warmup / 15 repeats /
1 GiB flush，`mean_device_busy_union_ms`），卡 6，`development-only-unlocked`。采用轮
`runs/ot-mlapaged-measure6-20261230c`（同代码三轮 25.78 / 25.41 / 25.77，6 例均值等权）：

| 官方 case | latency_ms | MFU | MBU（参考） | max_abs_err |
|---|---:|---:|---:|---:|
| `ds-v3-32k-bfloat16-bfloat16` | 4.591126 | 33.6936% | 33.1333% | 9.765625e-4 |
| `ds-v3-4k-bfloat16-bfloat16` | 0.587189 | 32.9322% | 34.0462% | 9.765625e-4 |
| `ds-v3-4k-float16-float16` | 0.600955 | 32.1778% | 33.2664% | 1.220703e-4 |
| `ds-v3-mtp-bfloat16-bfloat16` | 1.171311 | 33.0155% | 17.0677% | 9.765625e-4 |
| `ds-v3-ragged-bfloat16-bfloat16` | 0.076921 | 10.4398% | 12.0030% | 1.5625e-2 |
| `kimi-k2-fp8-bfloat16-float8_e4m3fn` | 6.256251 | 12.3631% | 12.2472% | 2.441406e-4 |

**6 例等权均值 MFU 25.7703%**（目标 80，0/6 达标；IR 前提交 39.0751%，本路线 0.66×；4 个 16 位
大例 0.78–0.80×、ragged 0.43×、kimi 0.29×）。Profiler（`PipeUtilization`）：4k 单次 592 µs，
`aic_mac_ratio 0.438`（259 µs，与 IR 同量级）、`aic_mte1_ratio 0.366`（217 µs，IR ~169 µs）、
`aic_scalar_ratio 0.162`、`aiv_vec_ratio 0.087`、`cube_utilization 91.18%`（128 tasks/28 核 5 波）；
kimi 的 `_fp8_dequant_kernel` 3.650 ms + 主内核 2.575 ms。全部 15 样本逐例保留在
`runs/ot-mlapaged-measure6-20261230c/results.jsonl`，无离群删除。

## 局限与回退

- 三个编译器卡点决定了 80% 不可达（本轮都有实际错误输出）：(1) fp8→bf16 的转换图不能做 dot
  操作数（`cannot lower producer graph to a padded NZ scatter`），原生 fp8 cast 预转换报
  `static vector expansion exceeds 1024 tiles`，位域 bitcast 非法，主内核手算转换 UB 溢出
  （707968 B > 253952 B）→ kimi 只能用整池算术预转换；(2) split-KV+combine（ragged 的唯一救法，
  只有 16/28 核在用）被跨核 sync 校验拒绝（`logical Event can repeat without a recognized
  cross-core acknowledgement protocol`）；(3) 手写 1-tile-lag 被跨核 event 槽位预算拒绝
  （`cross-core Event requires more physical slots`，events=28, edges=302）。
- 4 个 16 位大例的缺口是 MTE1/scalar 与每页两次 AIC↔AIV 握手：MAC 时间与 IR 相同（~259 vs
  ~262 µs），但 MTE1 217 vs ~169 µs；源码可调项 stages 1/2/3、num_warps 4/8、loop_unroll、
  BM=32、block_table 预取、列块 128/512 全部实测为负或编译/运行失败（详见 `candidate/README.md`）。
- 协议与噪声：`development-only-unlocked`，卡 6 无锁频/无独占；三轮均值 25.77–25.78（b 轮 4k
  两例有窗口尖峰 25.41）。正式评审前应在锁频窗口复测。
- FP8 验证依赖本地驱动的两条 uint8 位视图桩（reference 的 `kv_cache[pages]` 与
  `_unchanged` 比较；aclnnIndex/aclnnIsClose 不支持 `float8_e4m3fn`）；容差与参考数学未改，
  共享 tree 未改。正式 runner 需先合入共享 FP8 参考修复。
- 回退：本路线把候选整体替换为 3 个文件，没有环境门；要回到 AscendNPU-IR 直接恢复
  `runs/backup-mlapaged-ir-20261230/` 下的 candidate/results/environment/submission/experience
  即可（sha 记录在该目录 README 与 `candidate_sha256.txt`）。

## 下一步

1. 上游支持 AIV 上 fp8→bf16 的向量转换写入 L1（IR v5fp8 的 `vcvt` 路径）或 fp8 dot，解除 kimi
   的整池预转换（12.4% → 约 30%+，6 例均值约 +3 点）。
2. 修 split-KV 的跨核 sync 校验或给出等价合法写法，让 ragged 从 16 task 拆到 28 核以上
   （10.4% → 约 18–20%，均值约 +1.3 点）。
3. 放宽跨核 event 槽位（或自动跨迭代重叠），让手写 1-tile-lag 能编译，把 MTE1/握手与 MAC 重叠
   （4 个大例 33% → 乐观 36–38%，均值约 +2–3 点）。
4. 在锁频/独占窗口用官方 runner 复测 6 例并把 protocol 升级；同窗复测本轮的批次噪声。
5. 共享 `workloads/attention/mla.py` 的 FP8 参考与 `workloads/numerics._unchanged` 的 FP8 分支由
   lead 推公共修复，合入后去掉本地两条 uint8 桩并重跑 6/6。

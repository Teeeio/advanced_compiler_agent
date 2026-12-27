# GQAVarlenFwdOp · S3 优化收尾经验（fanfangfei，2026-12-27，卡 6）

- 目标：`Teeeio/advanced_compiler_agent`（`team` 分支）`operators/GQAVarlenFwdOp/submission/`；
  新仓规则 **MBU ≥ 80**（`check.py --describe` / `catalog.json`）。旧 12-17 的 33 例 MFU 14.752%、
  MBU 8.438%（read-flush / 5 repeats / 1575.4 GB/s）仅作历史参考，不能与当前口径直接比较。
- 证据：`work/submit/runs/gqa-20261227-card6-r1`（默认驱动）、`gqa-20261227-card6-r2`（提交轮，
  driver-only FP8 桩）、`gqa-probe-onlinefix0-card6` 与 `gqa-probe-onlinefix0-fresh-card6`
  （ONLINE_FIX=0 反证，含干净 `TILELANG_CACHE_DIR`）。只用卡 6；`source_changed=false`；
  protocol `development-only-unlocked`；官方 verify + 官方 `ProfilerTimer`（3/15/1GiB）。
- 本轮 candidate 13 个文件与开发树工作树**逐字节一致**（未改 `src/`、未改 candidate 数值路径）。

## 优化原理

1. **packed varlen GQA 的默认链**：共享 `kernels/ascend/__init__.py` 的 GQA 门默认
   `TILEOPS_GQAVARLEN_SIDE=1`、`_QROPE=1`、`_QROPE_SIMD=1`、`_QROPE_QCACHE=1`、`_ONLINE_FIX=1`，
   装配出 7 个注册 key：`ascend`、`ascend-v16`、`ascend-v37kt`、`ascend-v37kt-sidefix`、
   `ascend-v37kt-qrope`、`ascend-v37kt-qrope-simd`、`ascend-v37kt-qrope-qcache`（后者
   `preferred_over` 覆盖其余 6 个）。本轮路由：12 例 RoPE/FP8 非 sink → qcache，1 例 FP8+sink
   （`llama-8b-fp8-sink-float8_e4m3fn-bfloat16`）→ qrope-simd，其余 20 例非 RoPE 16-bit → sidefix。
2. **这一组 image 想省的是什么**（引用共享 init 里 2026-12-20/21 的 A/B 注释，33 例 MFU 旧口径）：
   交付版 v37p **14.752%** → `SIDE=1` **17.632%** → `QROPE=1` **18.619%**
   → `QROPE_SIMD=1` **19.129%** → `QROPE_QCACHE=1` **19.272%**。sidefix 把 `forward()` 里 eager
   PyTorch 的 RoPE / FP8 dequant 挪到设备 prep kernel；qrope 把 Q 的 RoPE/FP8 变换并进 attention
   的 Q 载入；qrope-simd 用 `T.SimdVF` 代替 `T.SimtVF`；qcache 再把 prep 结果按张量 identity +
   `_version` 记忆，稳态只跑 v37_kt64 attention。v37_kt64 是 KT=64 + ones column + v_l0 double buffer；
   bf16 无 sink 走 lcacc（冻结首 tile 行 max，P@V 留 L0C，每 task 一次 fixpipe 排放），fp16 因概率
   精度/指数范围只走 online 路径。
3. **当前瓶颈**（旧专项 `2026-11-26-GQAVarlen-cubevector重叠受阻` + 本轮数据）：cube 与向量体已完全
   重叠，AIV/AIC cycle 比约 2（向量侧主导）；v21 尝试把 QK gemm 拆 stage 做 cube/vector 双缓冲，
   但 `attend_segment` 的 `T.Pipelined` trip count 含 `T.max(0, …)`（window/空请求兜底）导致 TileLang
   判成非仿射循环、多缓冲不生效，long4k 4.257 → 4.567 ms（-7%），已回滚。因此 MBU 仍低：
   24 例均值 11.4122%，最高 `llama-70b-short-w256-bfloat16` 26.3786%，最低
   `llama-8b-q-lt-kv-float16` 5.7730%。
4. **目标差距是结构性的**：MBU = `declared_bytes / (latency × 1.6e12)`。以
   `llama-8b-uniform-float16` 为例，`declared_bytes=41,943,080`，80% 目标延迟 = 0.0328 ms，
   实测 0.210824 ms（差 6.4×）；`llama-70b-long-w1024-bfloat16` 目标 0.236 ms，实测 1.411225 ms；
   `llama-70b-short-w256-bfloat16` 目标 0.059 ms，实测 0.178879 ms。24 例实测 MFU 也只有
   8.65%–44.27%（最高 `qwen-ragged-rope-bfloat16` 44.2663%），说明这些例主要被向量侧/发射地板
   而非 HBM 带宽限制。故本轮按 S3 交 active，不冒充 S4。

## 实测结果

**协议**：官方 `workloads.numerics.verify`（每例 `o` 1/1 输出）+ 官方
`benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、
`metric=mean_device_busy_union_ms`），卡 6，`development-only-unlocked`（site guard 只服务设备 0、
无 clock lock），15 样本全部保留、不删样本。

**两轮**（同候选、同命令；r2 只比 r1 多 driver-only 的 FP8 `_unchanged` 桩）：

| 轮次 | run-dir | measured | verify failed | 等权均值 MBU | 15 样本中 >1.5×中位数 |
|---|---|---:|---:|---:|---:|
| r1（默认驱动） | `runs/gqa-20261227-card6-r1` | 19 | 14（9 数值 + 5 FP8 harness） | 11.9913%（19 例） | 0 |
| **r2（提交轮）** | `runs/gqa-20261227-card6-r2` | **24** | **9（全部为 v37 online group=8）** | **11.4122%（24 例）** | **0** |

r2 与 r1 的 19 个共同 measured 例：r2 相对 r1 的平均延迟差 **-0.066%**（范围 -0.49%～+0.24%），
两轮一致。r1 里 5 个 FP8 例的失败是 driver 未加 FP8 桩（`_unchanged` 的 `aclnnIsClose` 不支持
float8），不是 kernel；加桩后 r2 通过。`check.py` 因 tested=24 < 39 不计算全量 score（S3 允许，
S4 才要求全量）。

**24 例实测**（按 MBU 降序；r2）：

| 官方用例 | max_abs_err | 耗时 ms | MBU | MFU |
|---|---:|---:|---:|---:|
| `llama-70b-short-w256-bfloat16` | 0.015625 | 0.178879 | 26.3786% | 19.3179% |
| `llama-8b-short-w256-bfloat16` | 0.015625 | 0.160848 | 16.2976% | 10.7417% |
| `llama-8b-uniform-rope-bfloat16` | 0.015625 | 0.172055 | 15.2837% | 13.3591% |
| `llama-8b-uniform-bfloat16` | 0.015625 | 0.172117 | 15.2306% | 13.3543% |
| `gpt-oss-rope-interleaved-bfloat16` | 0.015625 | 0.157953 | 14.9626% | 14.6924% |
| `gpt-oss-uniform-bfloat16` | 0.015625 | 0.158406 | 14.8940% | 14.6503% |
| `llama-70b-long-w1024-bfloat16` | 0.015625 | 1.411225 | 13.3745% | 39.0263% |
| `llama-8b-short-w256-float16` | 0.001953125 | 0.199672 | 13.1288% | 8.6531% |
| `llama-8b-uniform-rope-float16` | 0.001953125 | 0.211312 | 12.4443% | 10.8773% |
| `llama-8b-uniform-float16` | 0.001953125 | 0.210824 | 12.4343% | 10.9025% |
| `llama-8b-fp8-w256-float8_e4m3fn-bfloat16` | 0.00390625 | 0.160446 | 11.4371% | 10.7687% |
| `llama-8b-rope-partial-bfloat16` | 0.015625 | 0.142121 | 11.0689% | 15.4380% |
| `llama-70b-q-lt-kv-bfloat16` | 0.001953125 | 0.264412 | 10.9056% | 43.3631% |
| `llama-8b-fp8-float8_e4m3fn-bfloat16` | 0.00390625 | 0.171859 | 10.6776% | 13.3744% |
| `llama-8b-rope-partial-float16` | 0.001953125 | 0.166500 | 9.4482% | 13.1776% |
| `qwen3-fp8-ragged-float8_e4m3fn-bfloat16` | 0.00390625 | 0.304124 | 8.9122% | 39.6456% |
| `qwen-ragged-rope-bfloat16` | 0.015625 | 0.222355 | 8.3214% | 44.2663% |
| `llama-8b-long-w1024-bfloat16` | 0.015625 | 1.332334 | 7.8702% | 20.6686% |
| `llama-70b-fp8-q-lt-kv-float8_e4m3fn-bfloat16` | 0.00390625 | 0.263119 | 7.4723% | 43.5763% |
| `llama-8b-fp8-sink-float8_e4m3fn-bfloat16` | 0.00390625 | 0.249596 | 7.3520% | 9.2091% |
| `llama-8b-q-lt-kv-bfloat16` | 0.001953125 | 0.258217 | 7.1065% | 22.2018% |
| `gpt-oss-q-lt-kv-bfloat16` | 0.00390625 | 0.204813 | 7.0395% | 28.2613% |
| `llama-8b-long-w1024-float16` | 0.001953125 | 1.724917 | 6.0790% | 15.9645% |
| `llama-8b-q-lt-kv-float16` | 0.000244140625 | 0.317859 | 5.7730% | 18.0359% |

**9 例数值失败（0 计时，写 `failed`+reason）**：全部是 `heads/heads_kv=8` 的 v37_kt64 **online 路径**
（含 sink-mixed 2 例）：

| 官方用例 | max_abs | mismatched |
|---|---:|---:|
| `gpt-oss-q-lt-kv-float16` | 3.64453125 | 1013647/1048576 (96.7%) |
| `gpt-oss-rope-interleaved-float16` | 2.486328125 | 724362/1048576 (69.1%) |
| `gpt-oss-sink-mixed-bfloat16` | 2.09375 | 780342/1048576 (74.4%) |
| `gpt-oss-sink-mixed-float16` | 2.134765625 | 986749/1048576 (94.1%) |
| `gpt-oss-uniform-float16` | 2.46875 | 725825/1048576 (69.2%) |
| `llama-70b-long-w1024-float16` | 2.6328125 | 518993/1048576 (49.5%) |
| `llama-70b-q-lt-kv-float16` | 2.658203125 | 1007809/1048576 (96.1%) |
| `llama-70b-short-w256-float16` | 2.45703125 | 519104/1048576 (49.5%) |
| `qwen-ragged-rope-float16` | 2.0859375 | 862833/1048576 (82.3%) |

对照：同 group=8 的 bf16 无 sink 例（`gpt-oss-uniform-bfloat16` 14.8940%、
`llama-70b-q-lt-kv-bfloat16` 10.9056%、`llama-70b-long-w1024-bfloat16` 13.3745%）走 lcacc 全部通过；
group=4 的 llama-8b 例（`llama-8b-uniform-float16` 12.4343%、`llama-8b-q-lt-kv-float16` 5.7730% 等）
通过。这说明问题在 **online 路径的 group=8 行分组/`max_share` 处理**，不是 dtype/shape 预处理。

**ONLINE_FIX 反证**：`TILEOPS_GQAVARLEN_ONLINE_FIX=0`（覆盖共享 init 的 setdefault；模块
`_ONLINE_FIX` 实测 False）对 `llama-70b-q-lt-kv-float16` 与 `gpt-oss-sink-mixed-bfloat16` 做 probe：
- 共享 cache 的 probe 命中 r1 二进制（`begins to compile` 0 次），结果相同——不可作证据；
- **干净 `TILELANG_CACHE_DIR=.../tilelang-gqaprobe-fresh`** 重新编译 `main` 后，失败值仍与默认门
  **逐位相同**（2.658203125 / 2.09375，mismatch 96.1% / 74.4%）。因此该失败与 ONLINE_FIX 无关；
  把 ONLINE_FIX 的 `max_share=1` 限定到 `has_sinks` 的修法修不好 group=8 online（sink-mixed 本身
  就是 group=8 online），本轮未改候选。

**FP8 5 例（harness 限制，非 kernel）**：`llama-8b-fp8-float8_e4m3fn-bfloat16` 10.6776%、
`llama-8b-fp8-sink-float8_e4m3fn-bfloat16` 7.3520%、`llama-8b-fp8-w256-…` 11.4371%、
`llama-70b-fp8-q-lt-kv-…` 7.4723%、`qwen3-fp8-ragged-…` 8.9122%，`max_abs_err=0.00390625`。
官方 `_unchanged` 用 `torch.testing.assert_close` → `aclnnIsClose` 不支持 `DT_FLOAT8_E4M3FN`
（error 161002）；`tools-gqavarlen/measure_operator.py` 加 driver-only 的
`_fp8_safe_unchanged`（uint8 位视图 `torch.equal`，rtol=0/atol=0），dev 树未改。正式 runner 在同一
venv 上跑这 5 例仍会先撞该错误，需公共 PR 给 `workloads/numerics._unchanged` 补 float8 分支。

**6 例无实现**：`gemma4-26b-a4b-ragged-bfloat16`、`gemma4-26b-a4b-ragged-float16`、
`gemma4-31b-q-lt-kv-bfloat16`、`gemma4-31b-q-lt-kv-float16`、`gemma4-31b-uniform-bfloat16`、
`gemma4-31b-uniform-float16` 的 head_dim=512 被所有 7 个 key 的 `refusal()` 拒绝
（`requires head dim 64 or 128, got 512`），写 `failed`、无计时。

## 局限与回退

1. **未修**：9 例 v37_kt64 online + group=8 数值失败（最大 max_abs 3.64453125，最高 mismatch 96.7%）。
   需要改 `gqa_varlen_v37_kt64.py` 的 online 路径实现（行分组/`max_share` 与 lcacc 对齐），会动数值
   路径，超出本轮 60 分钟 S3 收尾；因此 24 例 measured 的均值不是全量成绩（`score=null`）。
2. **FP8 harness 限制**：driver 桩只解决测量；正式 runner/公共树仍会在 `_unchanged` 上失败，需公共
   PR 补 `float8_e4m3fn` 的精确位比较分支（与现有 complex-on-NPU 分支并列）。
3. **6 例 gemma D=512 无实现**：需要新增 head_dim=512 的 Ascend image，非本轮可完成。
4. **S3 不是 S4**：24 例等权均值 MBU 11.4122%，距 80% 差 68.59 个百分点；且 9 例失败 + 6 例无实现，
   不满足 S4 的全量正确与达标要求。
5. **缓存坑（必须记录）**：TileLang 缓存对 env 门控的代码变化并不总是换 key（ONLINE_FIX=0 的
   probe 在共享 cache 下 0 次编译、直接复用 r1 二进制）。以后做任何 env 门 A/B 必须用独立/干净的
   `TILELANG_CACHE_DIR`。本轮 r1 有 36 次 `begins to compile`（33 例 + flush 等，全部新编），
   r2 为 0（全部复用 r1，同 env 同候选）；决定性反证 probe 用了干净 cache。
6. **回退开关**：共享 init 的 `TILEOPS_GQAVARLEN_SIDE/QROPE/QROPE_SIMD/QROPE_QCACHE=0` 时
   sidefix/qrope 系列不 import，默认回到 `ascend-v37kt`（v37p）；`CVGQA_VARLEN_IMPL=v35p` 可把
   varlen 退回 v35。按共享 init 历史 A/B，回退会丢掉 qcache/qrope 的收益（33 例 MFU 19.272 → 14.752，
   旧口径）；本轮没有重做该 A/B，所以不把历史数字当本轮结果。
7. **可比性**：旧 33 例 MBU 8.438% 与本轮 24 例 11.4122% 的 case 集、flush、峰值都不同，不能直接说
   “提升了多少”；旧 33 例里有 6 个 gemma D=512 和 5 个 FP8 在旧口径下并未按本轮官方 verify 通过。

## 下一步

1. **修 v37 online + group=8**：优先对齐 lcacc 的行分组/`max_share`（online 路径下 group=8 的
   `max_share=8` 与 `=1` 都复现同值，需查 online softmax 的 token/row 映射与 sink/window mask 链），
   用官方 verify 逐例验证 9 个失败例，并回归 24 个已通过例（尤其 sink-mixed bf16/fp16 与 group=4）。
2. **公共 PR 同步**：共享 `kernels/ascend/__init__.py` 的 5 个 GQA 默认门、
   `kernels/ascend/attention/__init__.py` / `kernels/attention/__init__.py` 的接线、
   `workloads/numerics._unchanged` 的 float8 分支、以及 v37 online group=8 修复；候选 13 文件里 5 个
   前端是 HEAD 原样。
3. **补 6 个 gemma4 head_dim=512 实现**（或明确 target 不支持并在 workload 侧登记），让 39 例都能测。
4. **性能**：MBU 11.4122% → 80% 差距大；下一步仍是向量侧指令降载（`vsstb` 单块写、fp16 概率
   128-lane 寄存器）与解锁 cube/vector 重叠（为非 window causal 特化去掉 trip count 里的
   `T.max(0, …)`，让 `T.Pipelined` 仿射后再双缓冲；v21 已证非仿射会失效）。任何 A/B 用干净
   `TILELANG_CACHE_DIR`，按 lane 6 的站点 guard/无锁频限制如实标注 `development-only-unlocked`。
5. **判读**：`check.py --preview` 的 24/39、均值 11.4122%、9 例 online group=8、6 例 no-impl、
   5 例 FP8 harness 均为真实记录；`results.jsonl` 未补零、未编造、未删样本。

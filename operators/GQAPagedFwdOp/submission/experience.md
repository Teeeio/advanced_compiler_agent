# GQAPagedFwdOp 经验（S3 optimization，2026-12-29，卡 4）

- 新仓 `Teeeio/advanced_compiler_agent` 的 `operators/GQAPagedFwdOp/submission/`；
  owner `fanfangfei`，route `AscendNPU-IR`，stage `optimization`，status `active`。
- 本仓口径：**metric MBU，target 80，36 个 case**。本轮把此前 10 个失败例（9 FP8 + 1 softcap）
  全部支持，**36/36 可测**，`check.py` 的 `score` 可算。
- 候选 **29 个 `.py`**（26 个原有 + `gqa_paged_fp8.py`、`gqa_paged_softcap.py`、
  `gqa_varlen_softcap.py`；其中 3 个 `gqa_varlen_*` 与 GQAVarlenFwdOp 候选同版）；
  candidate 指纹与 results 指纹以 `submission.json` 和 `check.py --seal` 输出为准。
  共享 `kernels/ascend/__init__.py`（`7512e4a8…`）与
  `kernels/ascend/attention/__init__.py`（`f75b1c03…`）不改，只记入
  `environment.json.implementation_modules`。

## 优化原理

默认链仍是共享 `kernels/ascend/__init__.py` 的门把 `GQAPagedFwdOp:ascend` 重指向
`gqa_paged_rope.AscendGQAPagedRopeKernel`（paged-direct、rope-in-kernel、KT64、PS-any、
BREF、v35safe、online 修复）。本轮在最终注册类里按 call 加两条新路径（门都在**候选**
`gqa_paged_rope.py`，默认 1，可用同名环境变量置 0 回退）：

- `TILEOPS_GQAPAGED_FP8`：FP8 call（q 或 KV pages 为 float8_e4m3fn）走
  `gqa_paged_fp8.AscendGQAPagedFP8Kernel`。它沿用 base 的 de-page 结构：K/V 通过
  `uint8` 位视图 gather（torch_npu aclnnIndex 不支持 float8_e4m3fn），e4m3 值原样转到计算
  dtype；`q_scale`（per-request, per-KV-head）与 `k_scale`（[1] 或 [B,H_kv]）折到 score—
  per-tensor `k_scale` 折进 packed image 的 fp32 `sm_scale`（避免 fp16 q 再舍入），其余折进
  query—`v_scale` 乘到 attention 输出。packed 16-bit 镜像（v15/v19）本身不改。
- `TILEOPS_GQAPAGED_SOFTCAP`：softcap call 走 `gqa_paged_softcap`，它把
  `gqa_varlen_softcap`（v15 的 COW 副本，不注册 GQAVarlenFwdOp）挂到新的 packed key
  `v15softcap`；SIMD score 路径在 mask 前加 `softcap*tanh(score/softcap)`（fp32：clamp ±20 →
  exp(2x) → (e-1)/(e+1) → 乘回 softcap）。

官方参考侧：`workloads/attention/gqa/paged.py:191` 的 `k_pages[pages]` 在 torch_npu 上被
aclnnIndex 拒绝，`workloads.numerics._unchanged` 的 fp8 assert_close 也不支持。本轮只在
**本地测量驱动** `tools-gqapaged/measure_operator.py` 加 `--fp8-ref-uint8`（默认 off）：运行时
用 uint8 位视图做数值等价的页索引 gather，并对 fp8 输入做逐位不变性比较；容差仍是 workload
自带的 `Exact(rtol=2**-4, atol=2**-4)`，共享 tree 未改，`environment.json.reference_workaround`
如实记录。

结构瓶颈（本轮未改）：计算型 prefill 向量侧比 cube 重（llama-8b 历史 aiv 1.25e8 ≫
aic 5.48e7）；M=256 需 128 KiB L0A 超预算、`M·key_tile ≤ 16384` 封死、每 task 约 32 个
128-key 块的 L0C 累加是长串行链。80% MBU 在本结构仍不可达，本轮按 S3 提交。

## 实测结果

卡 4、冻结快照 `work/submit/gqapaged-r5-snap`，官方 verify + ProfilerTimer（3/15/1 GiB，
`development-only-unlocked`）两轮，全部保留：

| 轮 | run-dir | 36 例均值 MBU | MFU | 旧 26 例子集 MBU | >1.5× / >2× | source_changed |
|---|---|---:|---:|---:|---|---|
| r1（采用） | `gqapaged-20261229-card4-r5-r1` | **41.9502%** | 10.5586% | 54.8761% | 1 / 1 | false |
| r2 | `gqapaged-20261229-card4-r5-r2` | 41.6477% | 10.4983% | 54.4550% | 2 / 0 | false |

采用 r1（离群更少且均值更高）：**36/36 正确**（每例 `checked/total=1/1`，`max_abs_err`
3.05e-05–0.05859375，均在官方容差内），**score = 41.9502%**（目标 80，差 38.05pp），
9/36 ≥80% MBU、3/36 ≥90%。前提交 26/36（10 failed），26 例子集均值 **54.5574%**；本轮同一
26 例子集 **54.8761%**（+0.32pp，无整体回退）。新增覆盖的 **9 FP8 + 1 softcap 均值 8.34%**
（FP8 MBU 1.3–11%，softcap 27.66%），把 36 例均值从 54.88 拉到 41.95（-12.93pp）——**这是覆盖
代价**，不是旧 26 例性能回退。r1 的 `llama-70b-p16` -9.14pp 来自单个 2.85× 离群样本，r2 同
case +1.99pp，属噪声。逐例读数见 `candidate/README.md §5` 与 `results.jsonl`。

## 局限与回退

1. **均值被覆盖拉低**：9 FP8 + 1 softcap 均值 8.34%，是 36 例 score 只有 41.95% 的主因；
   FP8 走 eager de-page + `index_select` + 逐位 cast，`llama-8b-fp8*` prefill 实测约 5 ms。
   要提升需在 paged-direct kernel 内做 FP8 gather/scale，而不是 eager de-page，本轮时间盒未做。
2. **80% MBU 在本结构不可达**（向量墙/L0A/L0C 串行链），S4 仍需上游「双 semi 精化」+
   L0B 轮转双缓冲或改门槛。
3. **FP8 参考绕过只在驱动**：共享 tree 的 `workloads/attention/gqa/paged.py` 仍需公共 PR
   补位视图（同 PR #51 的 paged_cache_gather 做法）；否则官方 runner 重跑 FP8 会在参考处失败。
   本文所有 36 例 verify 都是 `--fp8-ref-uint8` 下通过。
4. **门与回退**：`TILEOPS_GQAPAGED_FP8=0` / `TILEOPS_GQAPAGED_SOFTCAP=0` 回到本轮前的拒绝；
   其余共享门见 candidate/README §2。`gqa_varlen_softcap` 不在 GQAVarlenFwdOp 的注册表里。
5. **候选来自工作树（不是 HEAD）**：`TileOPs-ascend950` HEAD `2362d1e`；29 个 candidate 文件
   与 GQAVarlen 候选有 3 个重叠文件；开 PR 由 lead 去重并带共享 init 门。
6. **协议/环境**：`development-only-unlocked`，卡 4 未锁频；r1 首轮 load 295、r2 load 171，
   两轮 `source_changed=false`；r1 有 1 个 >1.5× 样本，未删。

## 下一步

1. FP8 性能：把 eager de-page 的 uint8 gather + cast + scale 融合进 paged-direct v15/v19
   的 K/V load 路径（或写一个小的 gather+dequant kernel），目标把 FP8 prefill 的 5 ms 降回
   fp16 同档（约 1 ms），可将 36 例均值抬约 8–10pp。
2. softcap 27.66% 的 MBU 受 de-page 影响；可与 FP8 共用 paged-direct 改造。
3. 结构性上限仍按 S3 处理；S4 需上游双 semi 精化 + L0B 轮转双缓冲。
4. 公共 PR：29 个 candidate 文件 + 共享 `kernels/ascend/__init__.py` 门 +
   `kernels/ascend/attention/__init__.py` 接线 + 参考 FP8 位视图补丁。
5. 安静/锁频窗口复测 36 例，并与旧 154/5/1575.4 口径做 A/B/A。

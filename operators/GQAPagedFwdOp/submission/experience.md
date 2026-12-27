# GQAPagedFwdOp 经验（S3 optimization，2026-12-27，卡 5）

- 新仓 `Teeeio/advanced_compiler_agent` 的 `operators/GQAPagedFwdOp/submission/`；
  owner `fanfangfei`，route `AscendNPU-IR`，stage `optimization`，status `active`。
- 本仓口径（`scripts/stages/catalog.json` / `cases.json`）：**metric MBU，target 80，36 个 case**。
  旧公开申报的 `MFU 49.45%` 是代表 case `llama-8b-float16-float16` 的旧口径（read-flush / 5 repeats /
  约 371.4 TFLOPS），不是 26 例均值，也不能与本仓 36 例 MBU 均值直接比较。
- 候选 26 个 `.py`：24 个 ascend GQA kernel + `ops/attention/gqa/paged.py` +
  `kernels/attention/gqa/paged.py`（`candidate_sha256=8e21be30969d2c4fc93ee0b4f2b4e97b59658b67c870ec5dcf93e4ae1ba1c4cf`）；
  共享 `kernels/ascend/__init__.py`（`7512e4a8…`）与 `kernels/ascend/attention/__init__.py`（`f75b1c03…`）
  只以 `--module` 记入 `environment.json.implementation_modules`（28 项），不在候选。

## 优化原理

GQAPagedFwdOp 是分页 KV cache 上的 GQA 前向。当前 Ascend 默认链不在 Op 层做 eager de-page，而是由共享
`kernels/ascend/__init__.py` 的门把 `GQAPagedFwdOp:ascend` 依次重指向 paged-direct depage →
bf16 fallback → in-kernel RoPE（最终注册类是 `gqa_paged_rope.AscendGQAPagedRopeKernel`，
`impl_tag='depage-rope'`）：K/V 按 page_table 在 kernel 内直接取；RoPE 的 K 旋转一次并做 memo、Q 在 Q load
里旋转；page_size=64 走 KT64（K/V 直接 GM→L1）；page_size 不整除 key tile（如 48）的 rope 走 PS-any；
bf16 prefill 走 frozen-reference（BREF）与 `v37_kt64` 回退；`gqa_paged_v35safe` 把 v35 de-page 的
KL1/VL1 钳到 ≤4 消除数据竞争；`TILEOPS_GQAPAGED_FIX` / `TILEOPS_GQAVARLEN_ONLINE_FIX` 修 online softmax
的 max_share=1 与有限 seed 数值。这些门本轮全部默认开（shell 未 export），candidate 只带实现、
门与接线由公共 PR 单独带入。

历史收益（旧 `read-flush / 5 repeats / 1575.4 GB/s` 口径、26 可测 case MFU）：depage 翻默认
5.550→7.342%；rope-in-kernel + PS-any 7.974→8.435%；KT64 8.73→10.808%（`llama-8b-float16-float16`
51.45→64.67%、`llama-8b-rope-prefill-float16-float16` 49.25→60.12%、
`llama-8b-rope-prefill-bfloat16-bfloat16` 23.45→48.76%）；BREF/bf16 fallback 后 26 例 MFU 约 11.1–11.5%。
注意旧申报 failed 的 49.45% 只是代表 case `llama-8b-float16-float16` 的旧 MFU，且 26 例 MFU 均值远低于它。

本仓按 MBU 看，26 个可测 case 分两类：访存型 decode（历史 12-21 复核为 16/26，AI 4–16；当时 MBU 57–93%）的 MFU 理论
天花板只有 1.7–6.8%；计算型 prefill（`llama-8b-float16-float16`、两个 `llama-8b-rope-prefill-*`、
`qwen3-ragged-odd-bfloat16-bfloat16` 等）MFU 30–63%，但本轮 MBU 只有 9.62–17.82%。因此 26 例 MBU 均值被这
几个 MBU<20% 的 prefill/rope/window 例（8/26）和 latency-bound 小例拖到 55% 左右，距 80% 的 25pp 不是调度调参能补的。

结构瓶颈（来自 `work/perf/ops/full/05-GQAPagedFwdOp.md`、`14-GQAPaged专项分析-20261211.md` 与
12-21 收口 note，本轮未改源码）：计算型 prefill 的向量侧比 cube 重（llama-8b 历史记录
aiv 1.25e8 ≫ aic 5.48e7，约 2.3×）；M=128 时 L0A/L0B 各 64 KB、L0C 128/256 KB，
M=256 需要 128 KiB L0A（超预算），`M·key_tile ≤ 16384` 封死；每 task 约 32 个 128-key 块的 L0C
累加是一条长串行链（key_tile 128→256 在 12-11 实测 +36% 更慢）。结论是 80% MFU/MBU 在本结构下不可达，
核侧已接近上限，所以本轮按 **S3** 提交当前默认链，而不是 S4。

## 实测结果

本仓 36 个官方 case 中 **26 个可测**；10 个失败行原样保留在 `results.jsonl`（不删样本）：
- 9 个 FP8 case（`llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn`、`llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16`、
  `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16`、`llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn`、
  `llama-8b-fp8kv-decode-float16-float8_e4m3fn`、`llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn`、
  `llama-8b-fp8kv-prefill-float16-float8_e4m3fn`、`qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn`、
  `qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16`）在官方 verify 的参考
  `workloads/attention/gqa/paged.py:191` 的 `k_pages[pages]` 处就被 torch_npu aclnnIndex 拒绝
  （`Tensor self not implemented for DT_FLOAT8_E4M3FN`，错误码 161002）；同时 Ascend 内核
  `gqa_paged.refusal` 也返回 `does not serve FP8 pages yet`；
- `llama-8b-p64-softcap-float16-float16` 的失败是内核 refusal：`ValueError: tileops: does not serve softcap`。

卡 5 上跑了两轮官方 verify + ProfilerTimer（3 warmup / 15 repeats / 1 GiB flush，
`development-only-unlocked`），两轮全部保留：
- r1 `gqapaged-20261227-card5-r1`：26/26 正确，均值 **MBU 54.8338% / MFU 11.4909%**，
  >1.5× 离群样本 4 个（2 个 case），>2× 0 个；
- r2 `gqapaged-20261227-card5-r2`：26/26 正确，均值 **MBU 54.5574% / MFU 11.4727%**，
  >1.5× 离群样本 3 个（3 个 case），>2× 0 个。
采用 **r2**（污染最少；gqapaged-20261227-card5-r2）：26/26 正确（每例 `checked/total=1/1`，
`max_abs_err` 3.05176e-05–0.0078125），26 例等权均值 **MBU 54.5574% / MFU 11.4727%**
（目标 80% MBU，差 **25.44pp**；中位数折算 MBU 55.3294% 仅作噪声诊断）；9/26 达 80% MBU，
2/26 达 90%，13/26 达 60%；有离群的 case：`gpt-oss-sink-decode-bfloat16-bfloat16`、`llama-70b-p256-float16-float16`、`llama-8b-rope-decode-bfloat16-bfloat16`。

关键读数（采用轮，完整 26 行见 `submission/results.jsonl` 与 candidate/README §5）：
- prefill / rope 低 MBU 组：`llama-8b-float16-float16` 1090.48µs / MBU 11.54% / MFU 63.06%；`llama-8b-rope-prefill-float16-float16` 589.80µs / MBU 10.78% / MFU 58.30%；
  `llama-8b-rope-prefill-bfloat16-bfloat16` 661.10µs / MBU 9.62% / MFU 52.01%；`qwen3-ragged-odd-bfloat16-bfloat16` 528.89µs / MBU 17.82% / MFU 29.99%；
  `qwen-ragged-rope-float16-float16` 47.14µs / MBU 11.32% / MFU 6.48%；`qwen-ragged-rope-bfloat16-bfloat16` 39.07µs / MBU 13.66% / MFU 7.82%；
  `gpt-oss-120b-window-bfloat16-bfloat16` 54.01µs / MBU 15.77% / MFU 5.56%。
- 高 MBU decode 组：`llama-8b-p256-float16-float16` 365.27µs / MBU 91.95% / MFU 1.57%；`llama-8b-p256-cut-float16-float16` 369.13µs / MBU 88.88% / MFU 1.52%；
  `llama-8b-sliding-window-float16-float16` 387.76µs / MBU 86.64% / MFU 1.48%；`llama-8b-b64-p64-float16-float16` 371.91µs / MBU 90.40% / MFU 1.54%；
  `llama-8b-p64-float16-float16` 389.55µs / MBU 86.22% / MFU 1.47%；`llama-8b-32k-p64-float16-float16` 825.00µs / MBU 81.36% / MFU 1.39%。
- 中段：`llama-8b-serving-step-float16-float16` 602.60µs / MBU 55.73% / MFU 27.52%；`llama-8b-rope-decode-bfloat16-bfloat16` 144.80µs / MBU 58.44% / MFU 0.99%；
  `gpt-oss-sink-decode-bfloat16-bfloat16` 43.25µs / MBU 48.68% / MFU 1.67%；`llama-405b-p256-float16-float16` 68.74µs / MBU 61.26% / MFU 4.17%；
  `llama-70b-p256-float16-float16` 111.67µs / MBU 75.27% / MFU 2.57%。

与 12-21 全量复核（`work/perf/out/final-kpi-1221c`，26 例 MFU 11.081% / MBU 54.595%）相比，本轮
26 例均值（MFU 11.47% / MBU 54.56%）在同一档；其中
`llama-8b-rope-prefill-bfloat16-bfloat16` 本轮 MFU 52.01%
（1221c 为 33.65%，当时 BREF 优先于 KT64），`llama-8b-32k-p64-float16-float16` 本轮 MBU
81.36%（1221c 为 70.73%）；其余 case 的差异在噪声范围内。
本轮测的是当前工作树默认链，未改源码、未翻任何门。

## 局限与回退

1. **36 例全量 score 不成立**：10 个 case 无法出数（9 FP8 + 1 softcap），`check.py` 的 `tested=26`、
   `total=36`，`score=null`；因此只能按 S3 `optimization` 提交，不能按 S4 判定。FP8 既要在
   `workloads/attention/gqa/paged.py` 的参考里补 torch_npu 位视图（aclnnIndex / assert_close 不支持 FP8），
   也要在 Ascend 内核里实现 FP8；softcap 需要内核支持。这是全量 S4 的前置条件，不在本候选范围。
2. **80% MBU 在本结构不可达**：9/26 例已 ≥80%（高 MBU decode），但 8 个 prefill/rope/window case
   MBU 仅 9.62–17.82%，`llama-8b-float16-float16` 的 MFU 已到 63.06% 而其 MBU 只有
   11.54%。即便这 8 个 <20% 例全部抬到 80%，26 例均值也只有 (1418.49−103.61+640)/26≈75.19%，
   中段也必须同时提升才够 80%；历史 12-11 分析已证明受 M=256 的 128 KiB L0A、
   `M·key_tile ≤ 16384`、32 块 L0C 串行链与 aiv/aic≈2.3× 限制。
   16/26 个 decode case 的 MFU 理论天花板只有 1.7–6.8%，MFU 80% 同样不可达。
3. **旧口径不能直接比**：旧申报 `MFU 49.45%` 是 `llama-8b-float16-float16` 单 case 的 read-flush/5
   repeats/371.4 TFLOPS 读数；本轮同 case MFU 63.06%
   （1090.48µs；旧约 1.4191 ms / 49.45%），但本仓判的是 36 例 MBU 均值。
4. **门与回退**（都在共享 `kernels/ascend/__init__.py`，不在 candidate）：`GQAPAGED_DEPAGE=0` 回到 shipped base；
   `TILEOPS_GQAPAGED_BF16_FALLBACK=0`、`GQAPAGED_ROPE_INKERNEL=0`、`TILEOPS_GQAPAGED_PS_ANY=0`、
   `TILEOPS_GQAPAGED_KT64=0`、`TILEOPS_GQAPAGED_BF16_BREF=0`、`TILEOPS_GQAPAGED_V35_SAFE_PIPE=0` 分别退回对应镜像；
   `TILEOPS_GQAPAGED_FIX=0` / `TILEOPS_GQAVARLEN_ONLINE_FIX=0` 会恢复已知的 bf16 数值错误（不可回退）；
   `TILEOPS_GQAPAGED_V37_BODY=1` 会加载未入候选的 `gqa_paged_v37body`；`GQAPAGED_VARLEN_IMPL=v15|v19|hm` 可强制镜像。
5. **协议/环境**：本轮是 `development-only-unlocked`（未锁频、未独占，卡 5 与其它卡任务并行），
   不是 `ascend950-profiler-locked-v1`；r1 有 4 个 >1.5× 样本，r2 有 3 个，均未删样本。
6. **候选来自工作树而非 HEAD**：`TileOPs-ascend950` HEAD `2362d1e` 没有这些新增/修改；
   26 个 candidate 文件只是工作树快照，共享门/接线（`kernels/ascend/__init__.py`、
   `kernels/ascend/attention/__init__.py`）需由公共 PR 一起带入；`sources.json` 的
   `source_changed=false` 只说明测量期间源未变。

## 下一步

1. **上游（真正解 80% 的路）**：P/PV 不落 16-bit（PV 不走 cube，"双 semi 精化"）+ L0B 轮转双缓冲
   （现在 `k_l0/v_l0` version=1，每次拷贝→gemm 都要等 MTE1↔MMAD 握手）；L0B 64→80 KB。
   12-21 收口 note 判断本轮可试抓手全部 <1.5pp，需上游支持才能再上台阶。
2. **可试的小杠杆（<1.5pp）**：latency-bound 小 case 的固定开销（online/sink 多 kernel、
   page_table gather）；decode page_size=64 gather 效率。`llama-8b-serving-step-float16-float16`
   （MBU 55.73%）、`llama-8b-noncausal-float16-float16`
   （29.62%）、`llama-405b-p256-float16-float16`（61.26%）
   这类小例提升对均值影响有限，但比改 prefill 主墙便宜。
3. **全量 36 例**：给 FP8 参考补位视图（aclnnIndex / `_unchanged` 的 assert_close）+ Ascend 内核 FP8 路径，
   再给 softcap 路径；否则无法形成 36 例 score，也谈不上 S4。
4. **复测**：在安静/锁频窗口用官方 runner 重跑 26 例，并做当前默认链与旧 154/5/1575.4 口径的 A/B/A，
   记录逐例中位数与离群数（本轮 r1/r2 的 `samples_ms` 与逐例 record 全部保留）。
5. **公共 PR**：把 26 个 candidate 文件与共享 `kernels/ascend/__init__.py` 门、
   `kernels/ascend/attention/__init__.py` 接线一起提；与 GQAVarlenFwdOp 的提交在 `gqa_varlen*`
   上有重叠（同一工作树文件），PR 时按公共依赖去重。

# GLAFwdOp

[项目进度](../README.md) · [提交材料 df76cdfb](https://github.com/Teeeio/advanced_compiler_agent/tree/df76cdfb88dea381cb32b6a9c57998fc7ef546bb/operators/GLAFwdOp/submission) · 2026-12-28

[![GLAFwdOp · MBU 与用例覆盖](../versions/GLAFwdOp/df76cdfb88dea381cb32b6a9c57998fc7ef546bb.svg)](../versions/GLAFwdOp/df76cdfb88dea381cb32b6a9c57998fc7ef546bb.svg)

**自动摘录**　本轮　补交lixing的迁移实现，wangsicheng接手 · 下一步　先验证解码及非整块的预填充，再逐例核对 12 个输出集合

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 12 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 12 条记录平均 MBU 23.4511%，不计入本轮成绩。

**下一步**　先验证解码及非整块的预填充，再逐例核对 12 个输出集合。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 12 例均待复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 12 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-b1-d64-bfloat16` | final_state 1×32×64×64 float32 · g 1×1×32×64 bfloat16 · initial_state 1×32×64×64 float32 · k 1×1×32×64 bfloat16 · o 1×1×32×64 bfloat16 · q 1×1×32×64 bfloat16 · v 1×1×32×64 bfloat16 | — | 未提交 | — | — | — |
| `decode-b8-d128-bfloat16` | final_state 8×32×128×128 float32 · g 8×1×32×128 bfloat16 · initial_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-first-token-float16` | final_state 3×24×128×128 float32 · g 3×1×24×128 float16 · k 3×1×24×128 float16 · o 3×1×24×128 float16 · q 3×1×24×128 float16 · v 3×1×24×128 float16 | — | 未提交 | — | — | — |
| `gla-continue-b4-bfloat16` | final_state 4×16×128×128 float32 · g 4×257×16×128 bfloat16 · initial_state 4×16×128×128 float32 · k 4×257×16×128 bfloat16 · o 4×257×16×128 bfloat16 · q 4×257×16×128 bfloat16 · v 4×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `gla-short-continuation-bfloat16` | final_state 1×16×128×128 float32 · g 1×257×16×128 bfloat16 · initial_state 1×16×128×128 float32 · k 1×257×16×128 bfloat16 · o 1×257×16×128 bfloat16 · q 1×257×16×128 bfloat16 · v 1×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-16k-bfloat16` | final_state 2×4×64×64 float32 · g 2×16384×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-2k-bfloat16` | final_state 2×4×64×64 float32 · g 2×2048×4×64 bfloat16 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-3000-bfloat16` | final_state 2×4×64×64 float32 · g 2×3000×4×64 bfloat16 · k 2×3000×4×64 bfloat16 · o 2×3000×4×64 bfloat16 · q 2×3000×4×64 bfloat16 · scale=0.125 · v 2×3000×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-4k-bfloat16` | final_state 2×4×64×64 float32 · g 2×4096×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 bfloat16 · o 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · v 2×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-8k-bfloat16` | final_state 2×4×64×64 float32 · g 2×8192×4×64 bfloat16 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-4x1k-bfloat16` | cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×4×64×64 float32 · g 1×4096×4×64 bfloat16 · k 1×4096×4×64 bfloat16 · o 1×4096×4×64 bfloat16 · q 1×4096×4×64 bfloat16 · v 1×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-ragged-float16` | cu_seqlens 5 int64 · final_state 4×16×128×128 float32 · g 1×4096×16×128 float16 · initial_state 4×16×128×128 float32 · k 1×4096×16×128 float16 · o 1×4096×16×128 float16 · q 1×4096×16×128 float16 · v 1×4096×16×128 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### GLAFwdOp · 迁移经验

### 优化原理

按长度调整分块，消除不规则序列的中间拷贝，解码走融合路径。预填充重点检查尾块与填充。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/GLAFwdOp/perf/perf_records.jsonl)，旧版 12 条记录的 MBU 均值为 23.4511%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `decode-b1-d64-bfloat16` | 2.6560 | 25.1604 | 同名待核 |
| `decode-b8-d128-bfloat16` | 22.9740 | 92.1768 | 同名待核 |
| `decode-first-token-float16` | 4.8750 | 61.6763 | 同名待核 |
| `gla-continue-b4-bfloat16` | 165.4490 | 11.1220 | 同名待核 |
| `gla-short-continuation-bfloat16` | 53.9660 | 8.5245 | 同名待核 |
| `prefill-16k-bfloat16` | 368.5370 | 14.2707 | 同名待核 |
| `prefill-2k-bfloat16` | 65.6590 | 10.1060 | 同名待核 |
| `prefill-3000-bfloat16` | 78.0740 | 12.4009 | 同名待核 |
| `prefill-4k-bfloat16` | 114.1060 | 11.6305 | 同名待核 |
| `prefill-8k-bfloat16` | 201.6230 | 13.0423 | 同名待核 |
| `varlen-4x1k-bfloat16` | 61.8970 | 10.8527 | 同名待核 |
| `varlen-ragged-float16` | 551.8630 | 10.4504 | 同名待核 |

### 局限与回退

与 DeltaNet 有同名用例。保留完整算子名作联合键。旧脚本中的站点路径仅在说明文字中做了脱敏。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

先验证解码及非整块的预填充，再逐例核对 12 个输出集合。

# DeltaNetFwdOp

[项目进度](../README.md) · [提交材料 e149e597](https://github.com/Teeeio/advanced_compiler_agent/tree/e149e597cf89d889a93564e4ae578d75a8a39206/operators/DeltaNetFwdOp/submission) · 2026-12-28

[![DeltaNetFwdOp · MBU 与用例覆盖](../versions/DeltaNetFwdOp/e149e597cf89d889a93564e4ae578d75a8a39206.svg)](../versions/DeltaNetFwdOp/e149e597cf89d889a93564e4ae578d75a8a39206.svg)

**自动摘录**　本轮　补交lixing的迁移实现，wangsicheng接手 · 下一步　确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 18 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 18 条记录平均 MBU 36.8644%，不计入本轮成绩。

**下一步**　确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 18 例均待复验。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 18 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-continued-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-continued-float16` | beta 8×1×32 float16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 float16 · o 8×1×32×128 float16 · q 8×1×32×128 float16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 float16 | — | 未提交 | — | — | — |
| `decode-fresh-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-l2norm-bfloat16` | beta 4×1×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×1×16×128 bfloat16 · o 4×1×16×128 bfloat16 · q 4×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-narrow-b17-bfloat16` | beta 17×1×6 bfloat16 · final_state 17×6×64×64 float32 · initial_state 17×6×64×64 float32 · k 17×1×6×64 bfloat16 · o 17×1×6×64 bfloat16 · q 17×1×6×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 17×1×6×64 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-cont-b4-bfloat16` | beta 4×257×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×257×16×128 bfloat16 · o 4×257×16×128 bfloat16 · q 4×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-continue-bfloat16` | beta 1×257×16 bfloat16 · final_state 1×16×128×128 float32 · initial_state 1×16×128×128 float32 · k 1×257×16×128 bfloat16 · o 1×257×16×128 bfloat16 · q 1×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-decode-b32-bfloat16` | beta 32×1×16 bfloat16 · final_state 32×16×128×128 float32 · initial_state 32×16×128×128 float32 · k 32×1×16×128 bfloat16 · o 32×1×16×128 bfloat16 · q 32×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 32×1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-12k-continued-bfloat16` | beta 2×12288×4 bfloat16 · final_state 2×4×64×64 float32 · initial_state 2×4×64×64 float32 · k 2×12288×4×64 bfloat16 · o 2×12288×4×64 bfloat16 · q 2×12288×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×12288×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-16k-bfloat16` | beta 2×16384×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-2k-bfloat16` | beta 2×2048×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-3000-bfloat16` | beta 2×3000×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×3000×4×64 bfloat16 · o 2×3000×4×64 bfloat16 · q 2×3000×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×3000×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-8k-bfloat16` | beta 2×8192×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-l2norm-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-l2norm-ragged-bfloat16` | beta 1×3000×6 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×6×64×64 float32 · k 1×3000×6×64 bfloat16 · o 1×3000×6×64 bfloat16 · q 1×3000×6×64 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×3000×6×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-4x1k-bfloat16` | beta 1×4096×4 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×4×64×64 float32 · k 1×4096×4×64 bfloat16 · o 1×4096×4×64 bfloat16 · q 1×4096×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-ragged-bfloat16` | beta 1×4096×16 bfloat16 · cu_seqlens 5 int64 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### DeltaNetFwdOp · 迁移经验

### 优化原理

将扫描状态保留在 UB 中，减少对全局内存的反复读写。解码与分块预填充分别调度，检查末状态。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/DeltaNetFwdOp/perf/perf_records.jsonl)，旧版 18 条记录的 MBU 均值为 36.8644%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `decode-continued-bfloat16` | 23.3060 | 90.6864 | 同名待核 |
| `decode-continued-float16` | 22.6990 | 93.1142 | 同名待核 |
| `decode-fresh-bfloat16` | 11.3870 | 93.5248 | 同名待核 |
| `decode-l2norm-bfloat16` | 7.1230 | 74.1853 | 同名待核 |
| `decode-narrow-b17-bfloat16` | 4.8770 | 43.5030 | 同名待核 |
| `deltanet-1.3b-cont-b4-bfloat16` | 87.2400 | 18.0997 | 同名待核 |
| `deltanet-1.3b-continue-bfloat16` | 29.1220 | 13.5552 | 同名待核 |
| `deltanet-1.3b-decode-b32-bfloat16` | 44.9300 | 94.0835 | 同名待核 |
| `prefill-12k-continued-bfloat16` | 272.1030 | 11.6662 | 同名待核 |
| `prefill-16k-bfloat16` | 359.7600 | 11.7269 | 同名待核 |
| `prefill-2k-bfloat16` | 53.5200 | 9.9874 | 同名待核 |
| `prefill-3000-bfloat16` | 73.7440 | 10.5661 | 同名待核 |
| `prefill-4k-bfloat16` | 195.2800 | 21.8560 | 同名待核 |
| `prefill-8k-bfloat16` | 184.5190 | 11.4543 | 同名待核 |
| `prefill-l2norm-4k-bfloat16` | 234.9250 | 18.1676 | 同名待核 |
| `prefill-l2norm-ragged-bfloat16` | 73.1220 | 8.2442 | 同名待核 |
| `varlen-4x1k-bfloat16` | 41.8280 | 12.9752 | 同名待核 |
| `varlen-ragged-bfloat16` | 180.6710 | 26.1624 | 同名待核 |

### 局限与回退

旧记录写的是入口 deltanet_fwd.py，所记摘要实际对应 _deltanet_chunked.py。第 4 轮和早期汇总分开保留。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测。

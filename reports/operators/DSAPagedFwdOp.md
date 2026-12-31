# DSAPagedFwdOp

[项目进度](../README.md) · [提交材料 1e36a388](https://github.com/Teeeio/advanced_compiler_agent/tree/1e36a388bd5ff36314cf1ddf132ed91c352defef/operators/DSAPagedFwdOp/submission) · 2026-12-30

[![DSAPagedFwdOp · MBU 与用例覆盖](../versions/DSAPagedFwdOp/1e36a388bd5ff36314cf1ddf132ed91c352defef.svg)](../versions/DSAPagedFwdOp/1e36a388bd5ff36314cf1ddf132ed91c352defef.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：单 Triton kernel，HEAD_BLOCK=16 在同一… · 下一步　按新仓官方 runner 对 3 例做 verify 与 3/15/1GiB 计时并补齐…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 3 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 runner 对 3 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；重点核对 ds-v32-tp2-1k、ds-v32-32k、ds-v32-mtp-128k，后续再评估多 head 复用、split-KV 与 Cube 路径。

**提交说明**　切换到 OpenTileIR 候选（S1）：单 Triton kernel，HEAD_BLOCK=16 在同一 (b,s) 内共享 16 个 head 的 paged FP8 cache 行加载与算术 FP8 解码，并提供通用回退；本地开发阶段 3 例 verify 通过并完成 Stage 4 调优（相对初始基线约 -94%，final 0.20/0.31/0.62 s 量级）；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3.2 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-32k` | block_table 64×512 int32 · cache_seqlens 64 int32 · indices 64×1×2048 int32 · kv_cache 32768×64×656 uint8 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v32-mtp-128k` | block_table 16×2048 int32 · cache_seqlens 16 int32 · indices 16×2×2048 int32 · kv_cache 32768×64×656 uint8 · lse 16×2×128 float32 · o 16×2×128×512 bfloat16 · q 16×2×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v32-tp2-1k` | block_table 48×22 int32 · cache_seqlens 48 int32 · indices 48×1×2048 int32 · kv_cache 1056×64×656 uint8 · lse 48×1×64 float32 · o 48×1×64×512 bfloat16 · q 48×1×64×576 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

DSAPagedFwdOp 在 paged FP8 latent cache 上按 indices 稀疏 gather 并反量化。初始实现按每个 (b,s,h) 独立 program，每头重复加载同一 KV 行，瓶颈是 paged gather 与解码。OpenTileIR 候选使用 HEAD_BLOCK=16，在 H%16==0 时同一 (b,s) 的 16 个 head 共享页表解析、656B 行加载与 FP8 反量化，并用符号/指数/尾数位运算和 exp2 的算术解码替代 256 项 LUT gather。

### 实测结果

本地开发验证 3/3 PASS（官方 verify 函数，2/2 输出检查，max_abs_err 0.000977–0.001953）。本地 Stage 4 相对初始 OpenTileIR 基线：ds-v32-tp2-1k 3208577.75→201434.25 µs，ds-v32-mtp-128k 5118152.00→311714.03 µs，ds-v32-32k 10390750.00→621873.25 µs（基线为 Event 最小值，final 为 msopprof Task Duration 最小值）。上述为本地开发口径，未按新仓 3/15/1GiB 协议复测。

### 局限与回退

当前纯向量路径未使用 Cube，绝对耗时仍远高于现有 AscendNPU-IR 路线；32k 初始 baseline 因 program 数过多导致 msopprof 动态插桩失败，基线只能用 Event 记录，和 final 的 msopprof 口径并不完全等价。HEAD_BLOCK=16 依赖 H 可被 16 整除，非整除形状走通用回退；BLOCK_K=16 受 UB 约束，32 会超限。尚未做新仓官方采样，不能沿用旧路线成绩。

### 下一步

先用官方 runner 对全部 3 例验证与计时，尤其核对 ds-v32-tp2-1k 与 ds-v32-32k 的真实 MBU；若仍明显落后，继续验证多 head 共享 + split-KV/Cube 路径，并以 3 例全量正确且平均 MBU 提升作为保留标准。

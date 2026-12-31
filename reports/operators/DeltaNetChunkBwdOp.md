# DeltaNetChunkBwdOp

[项目进度](../README.md) · [提交材料 2d0bdff6](https://github.com/Teeeio/advanced_compiler_agent/tree/2d0bdff62fb56a02395f92e915277995b05258db/operators/DeltaNetChunkBwdOp/submission) · 2026-12-30

[![DeltaNetChunkBwdOp · MBU 与用例覆盖](../versions/DeltaNetChunkBwdOp/2d0bdff62fb56a02395f92e915277995b05258db.svg)](../versions/DeltaNetChunkBwdOp/2d0bdff62fb56a02395f92e915277995b05258db.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：13 个 Triton kernel 手工重算 DeltaNet… · 下一步　在合规 950PR 用官方 runner 的 implementation-factory 对 9 例做…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 9 例待验证，尚无正确性或性能结论。

**下一步**　在合规 950PR 用官方 runner 的 implementation-factory 对 9 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl；后续评估 tl.dot Cube 路径并减少 13 个 kernel 的启动与中间缓冲开销。

**提交说明**　切换到 OpenTileIR 候选（S1）：13 个 Triton kernel 手工重算 DeltaNet chunk forward/backward，输出 dq/dk/dv/dbeta。本地开发阶段官方 9 例 verify 通过并完成 Stage 4 调优（整算子 Event 最小 4424.79–56839.89 µs，多数 case 较基线下降 10%–62%，train-4k-float16 持平）；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 9 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | Au 1×16×256×64 bfloat16 · Aw 1×16×256×64 bfloat16 · S 1×16×5×128×128 float32 · beta 1×16×256 bfloat16 · chunk_size=64 · dbeta 1×16×256 bfloat16 · dk 1×16×256×128 bfloat16 · do 1×16×256×128 bfloat16 · dq 1×16×256×128 bfloat16 · dv 1×16×256×128 bfloat16 · k 1×16×256×128 bfloat16 · q 1×16×256×128 bfloat16 · u 1×16×256×128 bfloat16 · v 1×16×256×128 bfloat16 · w 1×16×256×128 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-bfloat16` | Au 2×4×16384×64 bfloat16 · Aw 2×4×16384×64 bfloat16 · S 2×4×257×64×64 float32 · beta 2×4×16384 bfloat16 · chunk_size=64 · dbeta 2×4×16384 bfloat16 · dk 2×4×16384×64 bfloat16 · do 2×4×16384×64 bfloat16 · dq 2×4×16384×64 bfloat16 · dv 2×4×16384×64 bfloat16 · k 2×4×16384×64 bfloat16 · q 2×4×16384×64 bfloat16 · u 2×4×16384×64 bfloat16 · v 2×4×16384×64 bfloat16 · w 2×4×16384×64 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-float16` | Au 2×4×16384×64 float16 · Aw 2×4×16384×64 float16 · S 2×4×257×64×64 float32 · beta 2×4×16384 float16 · chunk_size=64 · dbeta 2×4×16384 float16 · dk 2×4×16384×64 float16 · do 2×4×16384×64 float16 · dq 2×4×16384×64 float16 · dv 2×4×16384×64 float16 · k 2×4×16384×64 float16 · q 2×4×16384×64 float16 · u 2×4×16384×64 float16 · v 2×4×16384×64 float16 · w 2×4×16384×64 float16 | — | 未提交 | — | — | — |
| `train-2k-bfloat16` | Au 2×4×2048×64 bfloat16 · Aw 2×4×2048×64 bfloat16 · S 2×4×33×64×64 float32 · beta 2×4×2048 bfloat16 · chunk_size=64 · dbeta 2×4×2048 bfloat16 · dk 2×4×2048×64 bfloat16 · do 2×4×2048×64 bfloat16 · dq 2×4×2048×64 bfloat16 · dv 2×4×2048×64 bfloat16 · k 2×4×2048×64 bfloat16 · q 2×4×2048×64 bfloat16 · u 2×4×2048×64 bfloat16 · v 2×4×2048×64 bfloat16 · w 2×4×2048×64 bfloat16 | — | 未提交 | — | — | — |
| `train-2k-float16` | Au 2×4×2048×64 float16 · Aw 2×4×2048×64 float16 · S 2×4×33×64×64 float32 · beta 2×4×2048 float16 · chunk_size=64 · dbeta 2×4×2048 float16 · dk 2×4×2048×64 float16 · do 2×4×2048×64 float16 · dq 2×4×2048×64 float16 · dv 2×4×2048×64 float16 · k 2×4×2048×64 float16 · q 2×4×2048×64 float16 · u 2×4×2048×64 float16 · v 2×4×2048×64 float16 · w 2×4×2048×64 float16 | — | 未提交 | — | — | — |
| `train-4k-bfloat16` | Au 2×4×4096×64 bfloat16 · Aw 2×4×4096×64 bfloat16 · S 2×4×65×64×64 float32 · beta 2×4×4096 bfloat16 · chunk_size=64 · dbeta 2×4×4096 bfloat16 · dk 2×4×4096×64 bfloat16 · do 2×4×4096×64 bfloat16 · dq 2×4×4096×64 bfloat16 · dv 2×4×4096×64 bfloat16 · k 2×4×4096×64 bfloat16 · q 2×4×4096×64 bfloat16 · u 2×4×4096×64 bfloat16 · v 2×4×4096×64 bfloat16 · w 2×4×4096×64 bfloat16 | — | 未提交 | — | — | — |
| `train-4k-float16` | Au 2×4×4096×64 float16 · Aw 2×4×4096×64 float16 · S 2×4×65×64×64 float32 · beta 2×4×4096 float16 · chunk_size=64 · dbeta 2×4×4096 float16 · dk 2×4×4096×64 float16 · do 2×4×4096×64 float16 · dq 2×4×4096×64 float16 · dv 2×4×4096×64 float16 · k 2×4×4096×64 float16 · q 2×4×4096×64 float16 · u 2×4×4096×64 float16 · v 2×4×4096×64 float16 · w 2×4×4096×64 float16 | — | 未提交 | — | — | — |
| `train-8k-bfloat16` | Au 2×4×8192×64 bfloat16 · Aw 2×4×8192×64 bfloat16 · S 2×4×129×64×64 float32 · beta 2×4×8192 bfloat16 · chunk_size=64 · dbeta 2×4×8192 bfloat16 · dk 2×4×8192×64 bfloat16 · do 2×4×8192×64 bfloat16 · dq 2×4×8192×64 bfloat16 · dv 2×4×8192×64 bfloat16 · k 2×4×8192×64 bfloat16 · q 2×4×8192×64 bfloat16 · u 2×4×8192×64 bfloat16 · v 2×4×8192×64 bfloat16 · w 2×4×8192×64 bfloat16 | — | 未提交 | — | — | — |
| `train-8k-float16` | Au 2×4×8192×64 float16 · Aw 2×4×8192×64 float16 · S 2×4×129×64×64 float32 · beta 2×4×8192 float16 · chunk_size=64 · dbeta 2×4×8192 float16 · dk 2×4×8192×64 float16 · do 2×4×8192×64 float16 · dq 2×4×8192×64 float16 · dv 2×4×8192×64 float16 · k 2×4×8192×64 float16 · q 2×4×8192×64 float16 · u 2×4×8192×64 float16 · v 2×4×8192×64 float16 · w 2×4×8192×64 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

DeltaNetChunkBwdOp 的参考语义是对前向 chunk 公式重算后手工反向。OpenTileIR 路线受当前工具链限制，采用 13 个 Triton 向量 kernel 分阶段计算 prepare/fwd_state/attn_ops/chunk_op/dh_walk/梯度链，所有中间量保持 fp32。Stage 4 把状态行提取从 mask+sum 扫描改为直接从全局临时缓冲按行加载，并把 dbeta 的跨行计算改为按连续行点积，减少行/列动态索引和 strided load 开销。

### 实测结果

本地开发验证 9/9 PASS（官方 verify 函数，4/4 输出检查，max_abs_err 0.000244–0.003906）。本地 Stage 4 整算子 Event 最小值：train-2k-bfloat16 17326.94→6646.59 µs，train-2k-float16 9698.53→6708.36 µs，train-8k-bfloat16 31300.87→27486.20 µs，train-16k-bfloat16 62776.43→56839.89 µs，deltanet-1.3b-train-bfloat16 5511.19→4424.79 µs；train-4k-float16 约持平。上述为本地开发口径，尚未按新仓 3/15/1GiB 协议复测。

### 局限与回退

多 kernel 组合用 msopprof 无法稳定还原整算子时长，本地记录使用整算子 Event（warmup 2 次、5 次采样最小值），与单 kernel msopprof 或官方 ProfilerTimer 口径不能直接混算。13 个 kernel 产生额外 launch 与全局临时缓冲，当前未使用 tl.dot Cube 路径；不同 dtype/长度的收益不一致（train-4k-float16 持平），不支持形状仍需回归。Shared card noise 明显，正式成绩待独占或锁频窗口复测。

### 下一步

先用新仓官方 runner 对全部 9 例完成 verify 与 3/15/1GiB 采样，确认相对现有 AscendNPU-IR 实现的真实差距；随后优先验证减少 kernel 数量或引入 Cube 路径的候选，以 train-2k-bfloat16、train-16k-bfloat16 和 deltanet-1.3b-train-bfloat16 作为保留门槛。

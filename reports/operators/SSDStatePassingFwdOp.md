# SSDStatePassingFwdOp

[项目进度](../README.md) · [提交材料 4e1eff9b](https://github.com/Teeeio/advanced_compiler_agent/tree/4e1eff9ba3783d9050a42538fb9c79461aa760b8/operators/SSDStatePassingFwdOp/submission) · 2026-12-30

[![SSDStatePassingFwdOp · MBU 与用例覆盖](../versions/SSDStatePassingFwdOp/4e1eff9ba3783d9050a42538fb9c79461aa760b8.svg)](../versions/SSDStatePassingFwdOp/4e1eff9ba3783d9050a42538fb9c79461aa760b8.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：单 Triton kernel，BLOCK 按 N… · 下一步　按官方 runner 对 6 例做 verify 与 3/15/1GiB 计时并补齐…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 6 例待验证，尚无正确性或性能结论。

**下一步**　按官方 runner 对 6 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；与现有 AscendNPU-IR 63.449% MBU 同口径对比，再评估 chunk 串行限制与 90% 目标差距。

**提交说明**　切换到 OpenTileIR 候选（S1）：单 Triton kernel，BLOCK 按 N 自适应（128/256/4096），block<=512 且 NC%8==0 使用 8-chunk 批量加载/写回，保留状态驻留递推。本地开发阶段 6 例 verify 通过，Stage 4 相对基线约 -60% 到 -82%；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 6 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-flat-float32` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×8192 float32 · initial_states 1×64×8192 float32 · prev_states 1×16×64×8192 float32 · states 1×16×64×8192 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-init-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-init-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | — | 未提交 | — | — | — |
| `mamba2-2p7b-float16` | dA_chunk_cumsum 2×80×128 float32 · final_states 2×80×128 float32 · prev_states 2×128×80×128 float32 · states 2×128×80×128 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

SSDStatePassingFwdOp 沿 chunk 维做一阶指数衰减递推，输出 prev_states 与 final_states。OpenTileIR 实现按 (B*H, ceil(N/BLOCK)) 分 program，状态驻留并在每步先写 prev 再更新；Stage 4 按 N 自适应 BLOCK（N=128 用 128、flat N=8192 用 4096），并对小/中 BLOCK 且 NC%8==0 使用 8-chunk 批量加载/批量写回 kernel，摊薄串行 load/update/store 延迟。

### 实测结果

本地开发验证 6/6 PASS（官方 verify 函数，2/2 输出检查，max_abs_err ≤5.96e-8）。本地 Stage 4 final 相对初版：mamba2-1p3b-bfloat16 15.159→5.843 µs，mamba2-1p3b-float16 15.698→6.075 µs，mamba2-1p3b-init-bfloat16 16.542→6.498 µs，mamba2-2p7b-float16 147.227→40.678 µs，mamba2-1p3b-flat-float32 160.133→28.958 µs。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

### 局限与回退

递推沿 chunk 串行，NC 较大时仍受串行链限制；U>=16 过度展开或跨 head 合并会触发寄存器/布局回退，2D/1D HEAD_BLOCK 方案实测变慢。flat 路径不启用 8-chunk 批量而是保持大 BLOCK；本地共享卡噪声大，最终需官方 runner 复核。当前未与现有 AscendNPU-IR 63.449% MBU 在新协议下对照。

### 下一步

按官方 runner 对 6 例 verify 与 3/15/1GiB 计时，以 mamba2-1p3b-bfloat16、mamba2-2p7b-float16、mamba2-1p3b-flat-float32 为分档代表；若需继续优化，优先验证 chunk 串行链与前缀扫描方案，保留标准为 6 例全过且均值提升。

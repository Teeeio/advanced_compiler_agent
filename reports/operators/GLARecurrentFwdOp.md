# GLARecurrentFwdOp

[项目进度](../README.md) · [提交材料 ad3a73b0](https://github.com/Teeeio/advanced_compiler_agent/tree/ad3a73b0c544b1f14560ea49415a1a3057a2cd8d/operators/GLARecurrentFwdOp/submission) · 2026-12-30

[![GLARecurrentFwdOp · MBU 与用例覆盖](../versions/GLARecurrentFwdOp/ad3a73b0c544b1f14560ea49415a1a3057a2cd8d.svg)](../versions/GLARecurrentFwdOp/ad3a73b0c544b1f14560ea49415a1a3057a2cd8d.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：单 Triton kernel，DV_BLOCK=64/128… · 下一步　按官方 runner 对 8 例做 verify 与 3/15/1GiB 计时，补齐…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 8 例待验证，尚无正确性或性能结论。

**下一步**　按官方 runner 对 8 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl，并与现有 AscendNPU-IR 81.386% MBU 对照确认 OpenTileIR 是否更优，再决定后续优化。

**提交说明**　切换到 OpenTileIR 候选（S1）：单 Triton kernel，DV_BLOCK=64/128 自适应并复用 new_state 计算 o；B*H>=256 且 H%16==0 使用 block128 与 rounded bf16 readout。本地开发阶段 8 例 verify 通过，Stage 4 final 较初版约 -27% 到 -75%；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 8 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-h16-bfloat16` | gk 1×16×128 bfloat16 · k 1×16×128 bfloat16 · new_state 1×16×128×128 bfloat16 · o 1×16×128 bfloat16 · q 1×16×128 bfloat16 · scale=0.08838834764831845 · state 1×16×128×128 bfloat16 · v 1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h32-bfloat16` | gk 1×32×128 bfloat16 · k 1×32×128 bfloat16 · new_state 1×32×128×128 bfloat16 · o 1×32×128 bfloat16 · q 1×32×128 bfloat16 · scale=0.08838834764831845 · state 1×32×128×128 bfloat16 · v 1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h48-bfloat16` | gk 1×48×128 bfloat16 · k 1×48×128 bfloat16 · new_state 1×48×128×128 bfloat16 · o 1×48×128 bfloat16 · q 1×48×128 bfloat16 · scale=0.08838834764831845 · state 1×48×128×128 bfloat16 · v 1×48×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h64-bfloat16` | gk 1×64×128 bfloat16 · k 1×64×128 bfloat16 · new_state 1×64×128×128 bfloat16 · o 1×64×128 bfloat16 · q 1×64×128 bfloat16 · scale=0.08838834764831845 · state 1×64×128×128 bfloat16 · v 1×64×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h8-bfloat16` | gk 1×8×128 bfloat16 · k 1×8×128 bfloat16 · new_state 1×8×128×128 bfloat16 · o 1×8×128 bfloat16 · q 1×8×128 bfloat16 · scale=0.08838834764831845 · state 1×8×128×128 bfloat16 · v 1×8×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h32-bfloat16` | gk 8×32×128 bfloat16 · k 8×32×128 bfloat16 · new_state 8×32×128×128 bfloat16 · o 8×32×128 bfloat16 · q 8×32×128 bfloat16 · scale=0.08838834764831845 · state 8×32×128×128 bfloat16 · v 8×32×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h48-bfloat16` | gk 8×48×128 bfloat16 · k 8×48×128 bfloat16 · new_state 8×48×128×128 bfloat16 · o 8×48×128 bfloat16 · q 8×48×128 bfloat16 · scale=0.08838834764831845 · state 8×48×128×128 bfloat16 · v 8×48×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h64-bfloat16` | gk 8×64×128 bfloat16 · k 8×64×128 bfloat16 · new_state 8×64×128×128 bfloat16 · o 8×64×128 bfloat16 · q 8×64×128 bfloat16 · scale=0.08838834764831845 · state 8×64×128×128 bfloat16 · v 8×64×128 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

GLARecurrentFwdOp 是单步 GLA decode 的状态更新与 readout。OpenTileIR 实现按 (B*H, ceil(DV/DV_BLOCK)) 分 program，状态更新后留在 program 内复用计算 o，避免重复读 state。Stage 4 将 DV_BLOCK 从 32 提升到 64，并在 B*H>=256、H 被 16 整除时使用 DV_BLOCK=128 与 rounded bf16 readout，减少 program 数、q/k/gk 重复读和归约成本。

### 实测结果

本地开发验证 8/8 PASS（官方 verify 函数，2/2 输出检查，max_abs_err ≤1.22e-4）。本地 Stage 4 final 相对初版：serving-b1-h8-bfloat16 3.901→2.858 µs，serving-b1-h48-bfloat16 15.598→4.417 µs，serving-b8-h32-bfloat16 39.328→9.983 µs，serving-b8-h48-bfloat16 39.453→13.778 µs，serving-b8-h64-bfloat16 42.323→15.967 µs；其余 b1 case 也有改善。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

### 局限与回退

DV_BLOCK=128 与 rounded readout 仅在足够并行且 H 满足整除条件时启用；小 shape（如 serving-b1-h8-bfloat16）受 launch 地板限制，收窄配置反而回退。当前只完成本地共享卡开发测量，未按新仓官方协议采集，不能直接与现有 AscendNPU-IR 81.386% MBU 或正式验收比较。b1 与 b8 组收益差异大，需全量 8 例回归。

### 下一步

先用官方 runner 复测 8 例并与现有路线同口径对照；若 OpenTileIR 仍落后，重点检查 b1 小 batch launch 地板与 b8 分块规则，以 serving-b1-h8-bfloat16 和 serving-b8-h48-bfloat16 作为不退化门槛。

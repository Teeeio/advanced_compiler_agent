## 优化原理

GLARecurrentFwdOp 是单步 GLA decode 的状态更新与 readout。OpenTileIR 实现按 (B*H, ceil(DV/DV_BLOCK)) 分 program，状态更新后留在 program 内复用计算 o，避免重复读 state。Stage 4 将 DV_BLOCK 从 32 提升到 64，并在 B*H>=256、H 被 16 整除时使用 DV_BLOCK=128 与 rounded bf16 readout，减少 program 数、q/k/gk 重复读和归约成本。

## 实测结果

本地开发验证 8/8 PASS（官方 verify 函数，2/2 输出检查，max_abs_err ≤1.22e-4）。本地 Stage 4 final 相对初版：serving-b1-h8-bfloat16 3.901→2.858 µs，serving-b1-h48-bfloat16 15.598→4.417 µs，serving-b8-h32-bfloat16 39.328→9.983 µs，serving-b8-h48-bfloat16 39.453→13.778 µs，serving-b8-h64-bfloat16 42.323→15.967 µs；其余 b1 case 也有改善。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

## 局限与回退

DV_BLOCK=128 与 rounded readout 仅在足够并行且 H 满足整除条件时启用；小 shape（如 serving-b1-h8-bfloat16）受 launch 地板限制，收窄配置反而回退。当前只完成本地共享卡开发测量，未按新仓官方协议采集，不能直接与现有 AscendNPU-IR 81.386% MBU 或正式验收比较。b1 与 b8 组收益差异大，需全量 8 例回归。

## 下一步

先用官方 runner 复测 8 例并与现有路线同口径对照；若 OpenTileIR 仍落后，重点检查 b1 小 batch launch 地板与 b8 分块规则，以 serving-b1-h8-bfloat16 和 serving-b8-h48-bfloat16 作为不退化门槛。

## 优化原理

DSAPagedFwdOp 在 paged FP8 latent cache 上按 indices 稀疏 gather 并反量化。初始实现按每个 (b,s,h) 独立 program，每头重复加载同一 KV 行，瓶颈是 paged gather 与解码。OpenTileIR 候选使用 HEAD_BLOCK=16，在 H%16==0 时同一 (b,s) 的 16 个 head 共享页表解析、656B 行加载与 FP8 反量化，并用符号/指数/尾数位运算和 exp2 的算术解码替代 256 项 LUT gather。

## 实测结果

本地开发验证 3/3 PASS（官方 verify 函数，2/2 输出检查，max_abs_err 0.000977–0.001953）。本地 Stage 4 相对初始 OpenTileIR 基线：ds-v32-tp2-1k 3208577.75→201434.25 µs，ds-v32-mtp-128k 5118152.00→311714.03 µs，ds-v32-32k 10390750.00→621873.25 µs（基线为 Event 最小值，final 为 msopprof Task Duration 最小值）。上述为本地开发口径，未按新仓 3/15/1GiB 协议复测。

## 局限与回退

当前纯向量路径未使用 Cube，绝对耗时仍远高于现有 AscendNPU-IR 路线；32k 初始 baseline 因 program 数过多导致 msopprof 动态插桩失败，基线只能用 Event 记录，和 final 的 msopprof 口径并不完全等价。HEAD_BLOCK=16 依赖 H 可被 16 整除，非整除形状走通用回退；BLOCK_K=16 受 UB 约束，32 会超限。尚未做新仓官方采样，不能沿用旧路线成绩。

## 下一步

先用官方 runner 对全部 3 例验证与计时，尤其核对 ds-v32-tp2-1k 与 ds-v32-32k 的真实 MBU；若仍明显落后，继续验证多 head 共享 + split-KV/Cube 路径，并以 3 例全量正确且平均 MBU 提升作为保留标准。

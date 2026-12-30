## 优化原理

MHCPostFwdOp 计算量很小，语义等价于逐元素 fp32 乘加：h_post[b,e]*x_layer_out[b,c]+x_res[b,e,c]，再一次舍入为 bf16。OpenTileIR 实现用三维 grid (B, n, ceil(c_x/BLOCK)) 的元素级 Triton kernel，在 fp32 中完成乘加并用 mask 保护尾列，避免显式 matmul 与 shared/UB 管理。

## 实测结果

本地开发验证 3/3 PASS（官方 verify 函数，1/1 输出检查，max_abs_err=0）。本地 Stage 4 测量：hidden-1280 3.506→2.673 µs，hidden-1920 3.058→3.393 µs（回退），hidden-2560 3.866→3.861 µs。数据为一次 msopprof Task Duration 5 次最小值，任务时长约 3–4 µs，受共享卡噪声影响很大，不构成稳定收益结论；尚未按新仓官方协议复测。

## 局限与回退

三个官方 case 数据量仅 23–184 KB，耗时主要由 launch 与调度地板决定；BLOCK=512 在 hidden-1920 上观察到回退，不能声称全量提升。本地测量为共享卡开发口径，未做官方 3/15/1GiB 采样，也未与现有 AscendNPU-IR 3.552% MBU 的新协议结果对照。

## 下一步

先用官方 runner 对 3 例 verify 与计时，确认 launch 地板和样例波动；若 BLOCK=512 在 hidden-1920 不稳定，回退到较小 BLOCK 或按 c_x 分派，保留标准为 3 例全过且耗时不低于基线。

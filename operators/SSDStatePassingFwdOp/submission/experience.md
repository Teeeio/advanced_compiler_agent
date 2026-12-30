## 优化原理

SSDStatePassingFwdOp 沿 chunk 维做一阶指数衰减递推，输出 prev_states 与 final_states。OpenTileIR 实现按 (B*H, ceil(N/BLOCK)) 分 program，状态驻留并在每步先写 prev 再更新；Stage 4 按 N 自适应 BLOCK（N=128 用 128、flat N=8192 用 4096），并对小/中 BLOCK 且 NC%8==0 使用 8-chunk 批量加载/批量写回 kernel，摊薄串行 load/update/store 延迟。

## 实测结果

本地开发验证 6/6 PASS（官方 verify 函数，2/2 输出检查，max_abs_err ≤5.96e-8）。本地 Stage 4 final 相对初版：mamba2-1p3b-bfloat16 15.159→5.843 µs，mamba2-1p3b-float16 15.698→6.075 µs，mamba2-1p3b-init-bfloat16 16.542→6.498 µs，mamba2-2p7b-float16 147.227→40.678 µs，mamba2-1p3b-flat-float32 160.133→28.958 µs。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

## 局限与回退

递推沿 chunk 串行，NC 较大时仍受串行链限制；U>=16 过度展开或跨 head 合并会触发寄存器/布局回退，2D/1D HEAD_BLOCK 方案实测变慢。flat 路径不启用 8-chunk 批量而是保持大 BLOCK；本地共享卡噪声大，最终需官方 runner 复核。当前未与现有 AscendNPU-IR 63.449% MBU 在新协议下对照。

## 下一步

按官方 runner 对 6 例 verify 与 3/15/1GiB 计时，以 mamba2-1p3b-bfloat16、mamba2-2p7b-float16、mamba2-1p3b-flat-float32 为分档代表；若需继续优化，优先验证 chunk 串行链与前缀扫描方案，保留标准为 6 例全过且均值提升。

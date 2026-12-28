# 优化原理

HadamardTransformFwdOp 对小尺寸和非 2 次幂形状原本需要多次内核启动，且预填充路径的 GM→L1、片上计算和 UB→GM 完全串行。候选沿用并扩展混合 Cube/Vector 路径：预填充在 `hadamard_fp16.py` 与 `hadamard_prefill8192.py` 中使用 `a_l1`、`o_ub` 双缓冲（`T.annotate_buffer_versions`，保持 `c_ub` 单缓冲），使下一块输入预取与上一步向量计算、输出写回重叠，并在输出拷贝上使用 `l2_cache_ctrl="NORMAL_RED"`；非 2 次幂新增 `hadamard_nonpow2.py`，将原先 `bmm(B.T, v)` 加 `matmul(y, W)` 两次启动改为 28 核持久化单内核双 Cube 融合：Stage 1 直接输出转置布局 `[k,(r,a)]`，AIV 只做 fp32→bf16 转换并回传 L1，Stage 2 用 80×80 块对角基矩阵一次矩阵乘得到与输出布局一致的 `[80,128]`，L0C 直接写回 GM，并采用成对交错循环让 Stage 1/2 与 AIV 转换重叠。`hadamard.py` 中的调度、权重缓存和基矩阵缓存保留原有小形状快速路径。

# 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 7 个官方用例：7/7 正确性通过，唯一输出均完整检查，最大绝对误差不超过 0.03125。7 例等权平均 MBU 为 **98.519%**，平均逐例耗时 29.67 µs，超过 90% 目标。

逐例结果：`llama3-head-dim-bfloat16` 47.97 µs / MBU 174.88%，`llama-8b-prefill-bfloat16` 32.54 µs / 128.89%，`llama-8b-prefill-float16` 32.64 µs / 128.49%，`llama-70b-prefill-bfloat16` 72.60 µs / 115.54%，`non-pow2-order20-bfloat16` 14.36 µs / 91.30%，`llama-70b-decode-bfloat16` 4.42 µs / 29.65%，`llama-8b-decode-bfloat16` 3.14 µs / 20.88%。与正式基线同口径 3+3 A/B 相比，7 例平均 MBU 55.53%→98.76%、平均耗时 80.56→29.59 µs；非 2 次幂用例由 18.68→14.38 µs（MBU 70.17%→91.14%）。

# 局限与回退

**L2 口径告警**：预填充三例和 `llama3-head-dim-bfloat16` 的 MBU 超过 100%，是因为输出采用 `NORMAL_RED` 写回 L2，声明字节按完整写 HBM 计数但实际写回被 128 MiB L2 吸收；按默认写穿策略，预填 MBU 约 80%～90%，不能把当前读数当作真实 HBM 带宽超过 1.6 TB/s。两个 decode 用例仅 3.14/4.42 µs，受固定启动开销限制，单例 MBU 只有 20.88%/29.65%。负向试验：在第二趟蝶形后融合类型转换更慢（8B prefill 50.1 对 48.8 µs），已回退；`c_ub:2` 在 TileLang 0.1.15 下对 rows≥1024 出现每 8 行第 0 行错误的代码生成缺陷，因此 `c_ub` 保持单缓冲。计时未锁频，宿主机独占情况未核实；回退时可保留原单缓冲预填和小基矩阵路径。

# 下一步

保持当前 46ae457a 候选实现，等待维护者确认 L2 写回口径是否可接受，并按正式锁频协议复测 7 例、核对源码指纹。若验收要求写穿 HBM 口径，需要单列 `NORMAL_RED` 与否的对照或改用默认存储策略重新评估；decode 小形状不再做微调，后续如需进一步优化在 OpenTileIR 路线再进行。

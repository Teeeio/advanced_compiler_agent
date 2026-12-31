# GQADenseWithLSEFwdOp · AscendNPU-IR 经验

## 优化原理

官方 6 例是因果 GQA/MHA 前向并同时输出自然对数 LSE（D=128、BSHD、fp16/bf16）。自研 TileLang 混合内核采用 28 核持久化 LPT 任务表，把每个 `(b, h, q_tile, kv_tile)` 作为可独立调度的任务，只保留因果下三角块；QK/PV 在 fp32 L0C 跨 KV 累加，使用单遍无 running-max softmax（官方随机正态输入 logits 量级 O(1)，exp 不溢出），每个 query tile 只做一次倒数归一化并同时得到 LSE。S/P/O 保持硬件双目标（dual-destination）拷贝，避免第二轮尝试的 64 行拆行导致 FixPipe 带宽减半。

第三轮在保持 AutoSchedule 流水任务图不变的前提下加入输出 `WBH_RED` L2 写提示、GQA 形状 K/V `EXCLUSIV_FV` 读提示（MHA 保持 `NORMAL_LV`）、`finalize_out` 两行展开；第一轮 76.03% → 第二轮 78.01% → 第三轮 78.12% → 本轮复测 78.18%。失败的结构尝试也记录在此：把 `init_l/capture_last` 并入 softmax 的 2-VF 改动使短例退化到 70.5 µs、长例约 313 µs；显式给 `Q_shared/O_ub` 多版本使长例退化到约 303 µs；GQA 2 头共享 K/V 内核正确但短例 42.25 µs、长例 241.76 µs；手动 `T.Stage` 将 K/Q 搬运提前 1 拍后短例 37.9–38.4 µs 基本持平、长例 222 µs 变慢。

## 实测结果

官方 6 例 6/6 验证通过，O 最大绝对误差 fp16 0.001953、bf16 0.015625，LSE 最大误差 ≤1.669e-6。1 GiB 刷洗、预热 3 次、15 样本、FFTS device-busy 并集均值（`development-only-unlocked`）：6 例等权平均 MFU **78.18%**、MBU 41.73%、平均耗时 152.92 微秒。逐例：`llama-8b-short-float16` 38.02 µs / 60.45%，`llama-8b-short-bfloat16` 38.64 µs / 59.49%，`llama-8b-long-float16` 209.29 µs / 87.67%，`llama-8b-long-bfloat16` 209.77 µs / 87.47%，`llama-70b-long-bfloat16` 209.77 µs / 87.47%，`llama-8b-long-mha-bfloat16` 212.05 µs / 86.53%。回退测试 7/7 通过（非因果、window、softcap、自定义 scale、非对齐 S、D=64、非方形）。

## 局限与回退

短例只有约 38 µs、MFU 约 59%–60%，是平均 MFU 低于 80% 的主因；长例约 86%–88%，已接近当前内核结构上限。生成代码审计显示短例主循环中 K/Q GM→L1 与 QK MMAD 同拍（V 提前 2 拍），但手动把 K/Q 提前 1 拍并未带来速度收益，说明硬件 MTE2 队列已经覆盖了 K 的加载，短例更受向量路径、写回和流水同步限制；长例手动重排反而降低其它管线重叠。快路径只支持对齐因果方形 D=128、S≤2048、fp16/bf16、B≤7、H≤127，其余形状走回退；输出 `WBH_RED` 的选择尚未在其他负载上验证。

## 下一步

`llama-8b-short-float16` 与 `llama-8b-short-bfloat16` 仍是最值得攻的用例：在保持双目标拷贝与 6/6 正确性的前提下，评估减少每核尾波与短例固定开销、重新平衡 AIV 向量/MTE3 写回与 AIC 计算，或更彻底的任务融合；每次改动继续按 1 GiB flush、3 预热、15 样本 FFTS 并集口径复测，只有平均 MFU 超过 78.18% 且不退化长例才保留。

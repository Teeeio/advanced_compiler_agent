## 优化原理

`GQADenseBwdOp` 为 dense GQA/MHA backward（16 例全部 causal、D=128、S=512/2048）。当前本地最优 c102i 的核心：**flattened persistent pipeline**——把每核所有 block 的迭代展平成单个 `T.Pipelined` 循环，编译期生成 `gqa_meta_tab` 与 `gqa_iter_count`/`gqa_meta` 通过 `T.import_source`+`T.call_extern` 驱动运行时 loop bound，meta 位域打包 bx/g/j/flags（首迭代 clear_accum、末迭代 epilogue 存储、前 V 迭代加载 K/V），消除每 block 约 2.7–3.2 µs 的流水重启固定开销；MHA（group=1）直接复用 staged kernel + head-split，并用 gid 调度局部性把 inline delta 的 o/do 留在 L2；保留上一轮的调度局部性重排、输出 UB 异步写回 + `WBH_FV` L2 store hint、`_scaled_delta` 优化；70b-short GQA 回到旧 staged 内核 fallback。

## 实测结果

历史开发口径（profiler 净设备时间、1 GiB 清缓存、每轮 3 repeat 中位数，同进程交替 A/B；MFU 分母为 378.4704 TFLOP/s、MBU 分母 1.6 TB/s，与新仓固定峰值一致）：c102i 16 例平均 MFU **73.05%**、加权 **83.27%**、平均有效 MBU **46.90%**、总时延 4.906 ms；对照旧交付 C75 的 62.22% / 71.30% / 38.61%，c87 64.68% / 73.75% / 40.28%，c101 72.90% / 82.97% / 46.87%。逐例代表：`llama-70b-long-bfloat16` 89.45%（507.48 µs）、`llama-8b-long-float16` 87.76%、`llama-8b-short-bfloat16` 60.72%、`llama-70b-short-mha-bfloat16` 54.16%。正确性 pytest 20 passed（20/20）。

## 局限与回退

- 短序列 GQA/MHA 仍是短板（约 54–61% MFU）：`torch.zeros_like(q)` 占 6.5–7.3 µs（约 7% 时间），causal 对角 tile 零象限冗余占约 10% FLOPs；长序列已到 87–90%。
- 70b-short GQA（group=8,S=512）flatten 后慢约 4%，保留回退旧 staged 内核。
- 已否决并保留记录：flatten 左 buffer 版本 2、手动 slice buffer、do 复用、num_stages 3/5、自定义 zero kernel 等；对角 64×64 象限跳过受 L0C 256 KB 与 origin 限制未实施。
- 与旧交付比较口径不同（交付 baseline 为 12-10 快照，测于旧框架）；本轮尚未按新 3/15/1 GiB 官方协议复测。catalog 原登记 owner=liqianrui。

## 下一步

先按官方冻结用例跑 `--verify-only` 覆盖 16 例，再用 3/15/1 GiB 协议测 `llama-8b-short-float16`、`llama-70b-long-bfloat16`；若需继续冲 80%，优先做对角 64×64 独立 kernel 以去掉 zeros_like 与零象限冗余。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

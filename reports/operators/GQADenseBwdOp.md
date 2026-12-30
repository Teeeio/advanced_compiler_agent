# GQADenseBwdOp

[项目进度](../README.md) · [提交材料 82f215ef](https://github.com/Teeeio/advanced_compiler_agent/tree/82f215efc7c24023966d19235aaffb7c584e1318/operators/GQADenseBwdOp/submission) · 2026-12-29

[![GQADenseBwdOp · MFU 与用例覆盖](../versions/GQADenseBwdOp/82f215efc7c24023966d19235aaffb7c584e1318.svg)](../versions/GQADenseBwdOp/82f215efc7c24023966d19235aaffb7c584e1318.svg)

**自动摘录**　本轮　本地最优版 c102i（gqa_dense_bwd.py + impl）：flattened persistent… · 下一步　在官方环境验证 16 例（先 llama-8b-short-float16…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 16 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 16 例（先 llama-8b-short-float16、llama-70b-long-bfloat16）并按 3/15/1 GiB 计时；若评审认为归属仍应由原登记人提交，可在 PR 中说明后转交。

**提交说明**　本地最优版 c102i（gqa_dense_bwd.py + impl）：flattened persistent pipeline、MHA head-split、WBH 存储提示与调度局部性。历史开发口径 16 例平均 MFU 73.05%、加权 83.27%、平均 MBU 46.90%，20/20 正确；旧交付 C75 为 62.22%/71.30%/38.61%，本版更优。catalog 原登记 liqianrui，本轮由 duanyingjun 提交；尚未按新规范复测。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 8 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | dk 1×2048×8×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×8×128 bfloat16 · is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-float16` | dk 1×2048×8×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×8×128 float16 · is_causal=True · k 1×2048×8×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-mha-bfloat16` | dk 1×2048×64×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×64×128 bfloat16 · is_causal=True · k 1×2048×64×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-mha-float16` | dk 1×2048×64×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×64×128 float16 · is_causal=True · k 1×2048×64×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×64×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-bfloat16` | dk 2×512×8×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×8×128 bfloat16 · is_causal=True · k 2×512×8×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-float16` | dk 2×512×8×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×8×128 float16 · is_causal=True · k 2×512×8×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-mha-bfloat16` | dk 2×512×64×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×64×128 bfloat16 · is_causal=True · k 2×512×64×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-mha-float16` | dk 2×512×64×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×64×128 float16 · is_causal=True · k 2×512×64×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×64×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

### Llama 8B · 共 8 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`GQADenseBwdOp` 为 dense GQA/MHA backward（16 例全部 causal、D=128、S=512/2048）。当前本地最优 c102i 的核心：**flattened persistent pipeline**——把每核所有 block 的迭代展平成单个 `T.Pipelined` 循环，编译期生成 `gqa_meta_tab` 与 `gqa_iter_count`/`gqa_meta` 通过 `T.import_source`+`T.call_extern` 驱动运行时 loop bound，meta 位域打包 bx/g/j/flags（首迭代 clear_accum、末迭代 epilogue 存储、前 V 迭代加载 K/V），消除每 block 约 2.7–3.2 µs 的流水重启固定开销；MHA（group=1）直接复用 staged kernel + head-split，并用 gid 调度局部性把 inline delta 的 o/do 留在 L2；保留上一轮的调度局部性重排、输出 UB 异步写回 + `WBH_FV` L2 store hint、`_scaled_delta` 优化；70b-short GQA 回到旧 staged 内核 fallback。

### 实测结果

历史开发口径（profiler 净设备时间、1 GiB 清缓存、每轮 3 repeat 中位数，同进程交替 A/B；MFU 分母为 378.4704 TFLOP/s、MBU 分母 1.6 TB/s，与新仓固定峰值一致）：c102i 16 例平均 MFU **73.05%**、加权 **83.27%**、平均有效 MBU **46.90%**、总时延 4.906 ms；对照旧交付 C75 的 62.22% / 71.30% / 38.61%，c87 64.68% / 73.75% / 40.28%，c101 72.90% / 82.97% / 46.87%。逐例代表：`llama-70b-long-bfloat16` 89.45%（507.48 µs）、`llama-8b-long-float16` 87.76%、`llama-8b-short-bfloat16` 60.72%、`llama-70b-short-mha-bfloat16` 54.16%。正确性 pytest 20 passed（20/20）。

### 局限与回退

- 短序列 GQA/MHA 仍是短板（约 54–61% MFU）：`torch.zeros_like(q)` 占 6.5–7.3 µs（约 7% 时间），causal 对角 tile 零象限冗余占约 10% FLOPs；长序列已到 87–90%。
- 70b-short GQA（group=8,S=512）flatten 后慢约 4%，保留回退旧 staged 内核。
- 已否决并保留记录：flatten 左 buffer 版本 2、手动 slice buffer、do 复用、num_stages 3/5、自定义 zero kernel 等；对角 64×64 象限跳过受 L0C 256 KB 与 origin 限制未实施。
- 与旧交付比较口径不同（交付 baseline 为 12-10 快照，测于旧框架）；本轮尚未按新 3/15/1 GiB 官方协议复测。catalog 原登记 owner=liqianrui。

### 下一步

先按官方冻结用例跑 `--verify-only` 覆盖 16 例，再用 3/15/1 GiB 协议测 `llama-8b-short-float16`、`llama-70b-long-bfloat16`；若需继续冲 80%，优先做对角 64×64 独立 kernel 以去掉 zeros_like 与零象限冗余。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

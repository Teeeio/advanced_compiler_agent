# PagedKVCacheWriteFwdOp 经验（S3 · AscendNPU-IR）

## 优化原理

旧路线基线（已合入的 S1 快照来自旧仓 perf6-final-c3merge，当前 team 树内仍是早期简单实现，官方 7 例等权 MBU 11.07%）的核心瓶颈是三处：每个 token 串行经过 UB 的搬运/同步、FP8 转换与散射写回串行、写回没有利用 L2 写吸收。

候选实现（sha256 `02c02a51cb0f94a17a3834d3590a939f8d6ff13e0962f361b2280320bf05dd6c`）：
- **行瓦片 DMA + L2 策略**：K/V 以连续行瓦片一次 DMA 进 UB；16-bit 行写回用 `T.copy`（`WBH_FV`），读用 `NOTALLOC_KEEP`，把 L2 留给写回吸收；prefill 32 KiB/行瓦片落在 1:1 混合读写实测带宽地板（`llama-8b-prefill-bfloat16-bfloat16` 24.25 µs，声明字节 67.17 MB ≈ 2.77 TB/s 等效，HBM 读地板约 23.4 µs）。
- **FP8 量化路径显式同步与 2/4-tile 流水**：`tl.enable_auto_schedule=False` 手工管理 `MTE2_V`/`V_MTE3`/`MTE3_V`/`V_MTE2` 事件；4096-token 例把 103 个 2-tile 块折成 52 个 4-tile 单波块，K/V 装载与上一瓦片 MTE3 散射解耦，下一瓦片向量转换与当前散射重叠，并做满块/尾块分流 + `T.assume` 去掉编译器冗余边界判断；转换线程数保持 `rows*cols` 被 `threads*2` 整除以维持 float2 向量化。
- **小例针对性**：512 列 1024-token FP8 例把 K/V 合并为单个连续 UB tile（`rows=10`，1024 线程，52 块单 wave），并向标量 slot 读切换小行形状（`rows>8` 才用 slot DMA）；64-token decode 按 32 KiB/块选 `rows=4`。
- **K/V 成对散写**：每行只读一次 slot，交错发出 K/V 两条 512 B MTE3 拷贝。

## 实测结果

环境见 `environment.json`（Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15 / CANN 9.2.0，Ascend950PR_9579，`development-only-unlocked`）。官方 7 例 Verify 全部通过（`checked_outputs=2/2`，`max_abs_err=0.0`），同一完整轮 7/7 measured：

| 官方用例 | team 基线 µs | 候选 µs | 基线 MBU | 候选 MBU |
|---|---:|---:|---:|---:|
| `llama-8b-decode-bfloat16-bfloat16` | 6.48 | 2.13 | 5.06% | 15.41% |
| `llama-8b-decode-float16-float16` | 6.52 | 2.10 | 5.03% | 15.65% |
| `llama-8b-prefill-bfloat16-bfloat16` | 112.60 | 24.25 | 37.29% | 173.10% |
| `qwen3-235b-fp8-bfloat16-float8_e4m3fn` | 63.22 | 11.01 | 12.47% | 71.60% |
| `gpt-oss-120b-bfloat16-bfloat16` | 8.70 | 2.63 | 7.54% | 24.95% |
| `odd-tokens-and-page-float16-float16` | 4.27 | 1.47 | 0.11% | 0.31% |
| `qwen3-235b-fp8-fp16-float16-float8_e4m3fn` | 19.73 | 4.82 | 9.99% | 40.93% |
| **7 例等权平均 MBU** | — | — | **11.07%** | **48.85%** |

另一次完整干净轮平均 48.53%；冷 flush 交错 A/B（每次调用前 1 GiB flush，逐次 kernel 中位数，vs perf6 快照）：FP8 4096 13.55→11.0–11.4 µs（−16%）、FP8-FP16 5.18→4.69 µs（−9.5%）、prefill 25.76→24.45 µs（−5%），等权 45.7→约 50%。perf6 分层自测（L0 10/10、boundary 10/10、L1 2/2、L2 3/3）逐字节 `max_diff=0`。

## 局限与回退

- **90% 不可达**：7 例中 4 例是 <1.1 MB 的启动/调度地板用例——`odd-tokens-and-page-float16-float16`（7,224 B，1.1 µs 地板 → 绝对上限 0.40%）、两个 decode（524,800 B → 28.8%）、`gpt-oss-120b`（1,050,624 B → 57.6%）；即使其余大例都取乐观上限，等权均值绝对上限约 63%，现实约 53%。需维护者评估小用例口径或加权方式。prefill 已到 HBM 读地板，FP8 大例受 8192 条 512 B 散写描述符的 MTE3 吞吐约束（剩余估计 ≤1 µs）。
- **失败尝试**：SIMT 打包 uint32 lane store（44.55 vs 11.12 µs，慢 4×）；3-buffer 4-tile（+7%）、提前 K/V 预取（+6%）、合并 K/V 4-tile（+5.4%）、更细事件拆分（+5%）、单 tile 20 行替代合并 rows10（+4%）、16-bit 成对散写（prefill +6%）、16-bit 2-tile 流水（prefill 持平/gpt-oss +6%）、FP8 读 `NOTALLOC`（+1–7%）、WBH_PERS/WTS 写策略（+14–72%）、`T.min/T.max` 或显式 `isnan` 替换 `T.clamp`（破坏 float2 向量化或破坏 NaN 契约）。
- 未做 `ascend950-profiler-locked-v1` 锁频正式验收；驱动对 torch_npu FP8 与 GLA 重复注册做了仅局部、不改容差的绕行，共享 tree 修复后应可省略。

## 下一步

1. 维护者确认 7 例（尤其 4 个小用例）的 MBU 口径与 90% 目标可达性。
2. 若改口径或允许按大用例加权，再在独占锁频卡复测；当前候选可作为旧路线 S3 记录。
3. FP8 大例继续向 MTE3 散射地板收敛（≤1 µs 空间）；gpt-oss/decode/odd 已贴调度地板，不再追分。

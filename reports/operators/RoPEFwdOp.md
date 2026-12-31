# RoPEFwdOp

[项目进度](../README.md) · [提交材料 d28b1b38](https://github.com/Teeeio/advanced_compiler_agent/tree/d28b1b38345f5a754b6ce03cef3d3b1fbf0982bb/operators/RoPEFwdOp/submission) · 2026-12-30

[![RoPEFwdOp · MBU 与用例覆盖](../versions/RoPEFwdOp/d28b1b38345f5a754b6ce03cef3d3b1fbf0982bb.svg)](../versions/RoPEFwdOp/d28b1b38345f5a754b6ce03cef3d3b1fbf0982bb.svg)

**自动摘录**　本轮　grid 64→56 向量核、输入 NOTALLOC_KEEP/输出 WBH_FV L2 提示、补 job 越界保护 · 下一步　请维护者确认 RoPE 官方 7 例（尤其 5 个小用例）的字节数/目标口径是否可达 90%；继续优化…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 待技术复核** · 负责人 lvpanhao · AscendNPU-IR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 61.074%**，距 90% 目标还差 28.926 个百分点。

已测 7 例中，2 例的 MBU 达到 90%。最低的两例依次为 `interleaved-1d-2k-float16`（12.010%）、`neox-1d-2k-float16`（12.190%）。

**下一步**　请维护者确认 RoPE 官方 7 例（尤其 5 个小用例）的字节数/目标口径是否可达 90%；继续优化 interleaved-2d staged 内核向 neox-2d 快路径与纯拷贝地板（约 22.9µs）收敛。

**提交说明**　S3 性能优化（3/15 开发口径，CANN 9.2.0 + Python 3.12.9）：官方 7 例 Verify 全部通过，平均 MBU 34.06%→61.07%，仍低于 90% 目标。改动：grid 64→56 向量核、输入 NOTALLOC_KEEP/输出 WBH_FV L2 提示、补 job 越界保护。5 个小用例受启动/搬运地板限制，2d 用例受纯拷贝上限限制，当前官方 7 例纯拷贝理论上限均值约 73–76%。

[本路线历史最佳 61.074%](https://github.com/Teeeio/advanced_compiler_agent/commit/60b2db554edf51dd070bfebe0569af40cd0d7dec)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 7/7 · MBU 61.074%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `interleaved-1d-2k-float16` | base=10000.0 · input_layout=1d · output 2048×64 float16 · rope_layout=interleaved · x 2048×64 float16 | 0 | tileops | 2.728 | 12.010% | -77.990 |
| `interleaved-1d-5k-float32` | base=10000.0 · input_layout=1d · output 5120×128 float32 · rope_layout=interleaved · x 5120×128 float32 | 4.768e-07 | tileops | 5.514 | 59.425% | -30.575 |
| `interleaved-2d-2k-bfloat16` | base=10000.0 · input_layout=2d · output 2×2048×32×128 bfloat16 · rope_layout=interleaved · x 2×2048×32×128 bfloat16 | 0 | tileops | 35.752 | 117.316% | +27.316 |
| `neox-1d-2k-float16` | base=10000.0 · input_layout=1d · output 2048×64 float16 · rope_layout=neox · x 2048×64 float16 | 0 | tileops | 2.688 | 12.190% | -77.810 |
| `neox-1d-2k-float32` | base=10000.0 · input_layout=1d · output 2048×64 float32 · rope_layout=neox · x 2048×64 float32 | 2.384e-07 | tileops | 2.759 | 23.752% | -66.248 |
| `neox-1d-4k-bfloat16` | base=10000.0 · input_layout=1d · output 4096×128 bfloat16 · rope_layout=neox · x 4096×128 bfloat16 | 0 | tileops | 3.612 | 36.287% | -53.713 |
| `neox-2d-2k-float16` | base=10000.0 · input_layout=2d · output 2×2048×32×128 float16 · rope_layout=neox · x 2×2048×32×128 float16 | 0 | tileops | 25.186 | 166.535% | +76.535 |

## 提交者的分析与经验

### 优化原理

RoPEFwdOp 在 op 层按 manifest 参数生成 cos/sin 频率表并缓存（不在每次调用计时内），实际 kernel 只负责 `y = x*cos + rotate(x)*sin`。新仓官方 7 例按输入布局与旋转风格分派到三个 Ascend TileLang 内核：`rope.py::build_single_head`（4 个 1d 用例）、`rope.py::build → _batched.py::build_batched`（`neox-2d-2k-float16`）和 `rotation.py::_rotation_kernel → staged.py::build_staged_rotation`（`interleaved-2d-2k-bfloat16`）。

本轮候选（sha256 `2370a8e7…`）做了三类改动：

- **网格/块数 64 → 56**：Ascend950PR 实际只有 56 个向量核，原 64 块网格会多出 8 个尾块等待，形成第二波；改为 `min(56, jobs/tasks)` 后单波执行（`_batched.py`、`staged.py`、`rope.py` 的单头与通用多头路径）。
- **L2 缓存提示**：输入 `X` 的 GM→UB `T.copy` 加 `l2_cache_ctrl="NOTALLOC_KEEP"`，输出 `Y` 的 UB→GM `T.copy` 加 `l2_cache_ctrl="WBH_FV"`（三个内核的读写点），减少流式输入占用 L2 并保留写回吸收。
- **越界保护**：`_batched.py` 的 job 循环在 `grid=56` 不能整除 `jobs` 时补充 `if job < jobs:` 保护，避免尾步越界。

另：当前 team 快照存在 `GLAChunkFwdOp` 重复注册导致 `tileops.ascend` 后端无法加载，测量脚本仅对该重复注册做跳过 shim，未修改仓库源文件。

### 实测结果

环境：独立 CANN 9.2.0（五组件全部 9.2.0，DRIVER 25.7.rc1.10）+ Python 3.12.9 + torch 2.13.0+cpu + torch_npu 2.13.0.rc1 + TileLang 0.1.15，`Ascend950PR_9579`；协议 `development-only-unlocked`：预热 3 次、每次采样前 1 GiB flush、15 次独立 profiler 采样、设备忙时区间并集均值。官方 7 例全部通过 `Exact()` 默认 dtype 容差 Verify（`checked_outputs=1/1`）。

| 官方用例 | 基线（team） | 候选 | 候选 max_abs_err |
|---|---:|---:|---:|
| `neox-1d-2k-float16` | 3.188 µs / 10.28% | 2.688 µs / 12.19% | 0.0 |
| `neox-1d-2k-float32` | 3.495 µs / 18.75% | 2.759 µs / 23.75% | 2.38e-07 |
| `neox-1d-4k-bfloat16` | 4.856 µs / 26.99% | 3.612 µs / 36.29% | 0.0 |
| `neox-2d-2k-float16` | 54.933 µs / 76.35% | 25.186 µs / 166.54% | 0.0 |
| `interleaved-1d-2k-float16` | 3.450 µs / 9.50% | 2.728 µs / 12.01% | 0.0 |
| `interleaved-2d-2k-bfloat16` | 75.789 µs / 55.34% | 35.752 µs / 117.32% | 0.0 |
| `interleaved-1d-5k-float32` | 7.949 µs / 41.22% | 5.514 µs / 59.43% | 4.77e-07 |
| **7 例等权平均 MBU** | **34.063%** | **61.074%** | — |

### 旧版 7 例对照（不计入本轮成绩）

[原 PR #124](https://github.com/Teeeio/advanced_compiler_agent/pull/124) 使用 Llama 3、GPT-J 和 Phi-2 的模型用例。它们与 [#123](https://github.com/Teeeio/advanced_compiler_agent/pull/123) 的 7 个官方 `case_id` 均不相同。本轮继续采用 #123 的实现和计时记录，平均 MBU **61.074%**，按 S3 跟进。本次只核对历史材料，未重新上卡。

**可复用的方法**　先固定步长，分别测输入、输出和两者同时加 L2 提示的效果。旧版每例取 3 次中位数，平均 MBU 从[无提示的 68.428%](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261228/base.json) 变为[仅读 `NOTALLOC_KEEP` 的 68.707%](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261228/load_only.json)、[仅写 `WBH_FV` 的 83.066%](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261228/store_only.json)、[读写组合的 90.119%](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261228/cand_l2.json)。当前候选已使用这对提示。后续可按短序列、预填充和宽数据类型分开调步长，保留短序列回退对照。

[第 11 轮记录](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/opt_log.md) 将 `_STEP_PRE_SMALL` 从 16 改为 4、`_BT_SHIFT` 从 6 改为 3、`_STEP_PRE` 从 24 改为 32、`_STEP_WIDE` 从 32 改为 16。旧版 Llama 3 解码在步长 4 时为 3.930 µs，缩到 2 后退至 5.841 µs。这些参数仅适用于旧版分支，移植后需按官方用例重新验证。

**旧版测量条件**　Ascend950PR，CANN 9.2.1，TileLang 0.1.15。每例取 5 次单次调用的 `Task Duration` 中位数，以 1.6 TB/s 折算声明字节的 MBU，再等权平均。旧版 [12 月 28 日快照](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261228/final_snapshot_5rep.json) 为 94.464%，[12 月 29 日复测](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/perf/local_20261229/final_snapshot_5rep.json) 如下。差异不能直接归因于代码优化。新仓采用 CANN 9.2.0、预热 3 次和 15 次设备忙时区间并集均值。

| 旧版用例 | 12 月 29 日中位耗时（µs） | 历史 MBU |
|---|---:|---:|
| `llama3-8b-decode-b64-bfloat16` | 3.802 | 21.555% |
| `llama3-8b-prefill-4k-bfloat16` | 41.015 | 127.878% |
| `llama3-8b-prefill-4k-float16` | 41.324 | 126.922% |
| `llama3-8b-b2-2k-float32` | 69.123 | 151.727% |
| `gptj-6b-prefill-float16` | 31.205 | 134.444% |
| `gptj-6b-decode-b32-float16` | 3.433 | 19.095% |
| `phi-2-query-only-bfloat16` | 7.185 | 89.109% |
| **旧版均值（4/7 例达到 90%）** | — | **95.819%** |

原作者记录旧版精度检查通过 L0 13/13、L1 7/7、L2 3/3、边界 11/11，最大差值约 4.77 × 10⁻⁷。[旧版交付源码](https://github.com/Teeeio/advanced_compiler_agent/blob/8b5d15d1b860275707e8057fb7b44260b959ea11/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/RoPEFwdOp/kernel/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py) 与运行时副本内容一致，SHA-256 为 `04a2cddb836dd61673f62a02a8471cc6b8f634e2e0752f0a26a8cdb3c18b0636`，可据此追溯，旧版结果不写入当前 `results.jsonl`。

### 局限与回退

- **目标差距原因**：新官方 7 例中 5 个为 0.5–5 MiB 的小用例，设备忙时/搬运地板占主导。纯拷贝微基准（同样 L2 提示、56 块）实测：524KB 声明字节拷贝地板 2.459 µs → 理论最高 MBU 仅 13.3%；64MiB 声名字节流水线拷贝地板 22.885 µs → 最高 MBU 183.3%；据此 7 例纯拷贝理论上限均值仅约 73–76%，**当前用例集/口径下 90% 目标不可达**，需要维护者确认字节数/指标/用例设置。
- **回退记录**：尝试把 interleaved 多头也委托给 `_batched`（`_batched.py` 的 SimtVF 路径）后 `interleaved-2d-2k-bfloat16` 从 35.625 µs 退化到 53.860 µs，已回退保留 `staged.py` SimdVF 路径。`_staged` 目前 35.752 µs，仍慢于 `neox-2d-2k-float16` 的 25.186 µs 和纯拷贝地板 22.9 µs。
- 未改 `rotation.py` 的多头 interleaved 走 `staged` 的分派；`_llama_cached.py` 等未涉及本轮官方用例。未做正式锁频协议与 GPU 参考对照。

### 下一步

- 请维护者核对 RoPE 官方 7 例的 `declared_bytes`/目标口径（小用例 13–60% 的地板是否合理），或确认是否允许 `AscendNPU-IR` 以原路线口径继续。
- 继续优化 `staged.py` 的 interleaved-2d 路径（尝试 `T.Pipelined` 双缓冲、tile/heads 排布）向 22.9 µs 纯拷贝地板靠近；小用例（`neox-1d-2k-float16`、`neox-1d-2k-float32`、`interleaved-1d-2k-float16`）已接近 2.4–2.7 µs 搬运/启动地板，提升空间有限。若用例或目标调整后，重新按 3/15 协议采集并评估 S4。

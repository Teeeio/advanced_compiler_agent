## 优化原理

RoPEFwdOp 在 op 层按 manifest 参数生成 cos/sin 频率表并缓存（不在每次调用计时内），实际 kernel 只负责 `y = x*cos + rotate(x)*sin`。新仓官方 7 例按输入布局与旋转风格分派到三个 Ascend TileLang 内核：`rope.py::build_single_head`（4 个 1d 用例）、`rope.py::build → _batched.py::build_batched`（`neox-2d-2k-float16`）和 `rotation.py::_rotation_kernel → staged.py::build_staged_rotation`（`interleaved-2d-2k-bfloat16`）。

本轮候选（sha256 `2370a8e7…`）做了三类改动：

- **网格/块数 64 → 56**：Ascend950PR 实际只有 56 个向量核，原 64 块网格会多出 8 个尾块等待，形成第二波；改为 `min(56, jobs/tasks)` 后单波执行（`_batched.py`、`staged.py`、`rope.py` 的单头与通用多头路径）。
- **L2 缓存提示**：输入 `X` 的 GM→UB `T.copy` 加 `l2_cache_ctrl="NOTALLOC_KEEP"`，输出 `Y` 的 UB→GM `T.copy` 加 `l2_cache_ctrl="WBH_FV"`（三个内核的读写点），减少流式输入占用 L2 并保留写回吸收。
- **越界保护**：`_batched.py` 的 job 循环在 `grid=56` 不能整除 `jobs` 时补充 `if job < jobs:` 保护，避免尾步越界。

另：当前 team 快照存在 `GLAChunkFwdOp` 重复注册导致 `tileops.ascend` 后端无法加载，测量脚本仅对该重复注册做跳过 shim，未修改仓库源文件。

## 实测结果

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

历史对照：旧路线 `integrate_tmp` Round 11 在旧 manifest 大形状（llama3/gptj/phi）上达到 7 例平均 MBU 94.464%，但旧用例与本题新官方 7 例（小合成形状）不是同一套，不能作为新仓证据。

## 局限与回退

- **目标差距原因**：新官方 7 例中 5 个为 0.5–5 MiB 的小用例，设备忙时/搬运地板占主导。纯拷贝微基准（同样 L2 提示、56 块）实测：524KB 声明字节拷贝地板 2.459 µs → 理论最高 MBU 仅 13.3%；64MiB 声名字节流水线拷贝地板 22.885 µs → 最高 MBU 183.3%；据此 7 例纯拷贝理论上限均值仅约 73–76%，**当前用例集/口径下 90% 目标不可达**，需要维护者确认字节数/指标/用例设置。
- **回退记录**：尝试把 interleaved 多头也委托给 `_batched`（`_batched.py` 的 SimtVF 路径）后 `interleaved-2d-2k-bfloat16` 从 35.625 µs 退化到 53.860 µs，已回退保留 `staged.py` SimdVF 路径。`_staged` 目前 35.752 µs，仍慢于 `neox-2d-2k-float16` 的 25.186 µs 和纯拷贝地板 22.9 µs。
- 未改 `rotation.py` 的多头 interleaved 走 `staged` 的分派；`_llama_cached.py` 等未涉及本轮官方用例。未做正式锁频协议与 GPU 参考对照。

## 下一步

- 请维护者核对 RoPE 官方 7 例的 `declared_bytes`/目标口径（小用例 13–60% 的地板是否合理），或确认是否允许 `AscendNPU-IR` 以原路线口径继续。
- 继续优化 `staged.py` 的 interleaved-2d 路径（尝试 `T.Pipelined` 双缓冲、tile/heads 排布）向 22.9 µs 纯拷贝地板靠近；小用例（`neox-1d-2k-float16`、`neox-1d-2k-float32`、`interleaved-1d-2k-float16`）已接近 2.4–2.7 µs 搬运/启动地板，提升空间有限。若用例或目标调整后，重新按 3/15 协议采集并评估 S4。

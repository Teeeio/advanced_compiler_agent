# RMSNormFwdOp

[项目进度](../README.md) · [提交材料 f3f78a53](https://github.com/Teeeio/advanced_compiler_agent/tree/f3f78a539d0dcfcf69e9fc090e59ab37647e497f/operators/RMSNormFwdOp/submission) · 2026-12-28

[![RMSNormFwdOp · MBU 与用例覆盖](../versions/RMSNormFwdOp/f3f78a539d0dcfcf69e9fc090e59ab37647e497f.svg)](../versions/RMSNormFwdOp/f3f78a539d0dcfcf69e9fc090e59ab37647e497f.svg)

**自动摘录**　本轮　将固定 64 块网格改为按实际 56 个向量核发射，去掉第二波尾块 · 下一步　保持当前实现；等待维护者按正式锁频协议复测全部 34 例并核对环境与源码指纹

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 34 例，正确性通过 34 例。

**平均 MBU 105.618%**，相对 90% 目标的余量为 15.618 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 34 例中，27 例的 MBU 达到 90%。最低的两例依次为 `qwen3-8b-qk-norm-decode-bfloat16`（0.544%）、`llama-8b-decode-bfloat16`（0.716%）。

**下一步**　保持当前实现；等待维护者按正式锁频协议复测全部 34 例并核对环境与源码指纹。

**提交说明**　34 例全部正确且已测，平均 MBU 105.618% 达到 90% 目标。将固定 64 块网格改为按实际 56 个向量核发射，去掉第二波尾块；保留一遍融合与 UB 双缓冲路径。

[本路线历史最佳 105.618%](https://github.com/Teeeio/advanced_compiler_agent/commit/f3f78a539d0dcfcf69e9fc090e59ab37647e497f)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 31/31 · MBU 106.222%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-13b-prefill-bfloat16` | normalized_shape=[5120] · output 2048×5120 bfloat16 · weight 5120 bfloat16 · x 2048×5120 bfloat16 | 0.03125 | tileops | 18.558 | 141.290% | +51.290 |
| `llama-405b-decode-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 1×16384 bfloat16 · weight 16384 bfloat16 · x 1×16384 bfloat16 | 0 | tileops | 2.696 | 2.279% | -87.721 |
| `llama-405b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 2048×16384 bfloat16 · weight 16384 bfloat16 · x 2048×16384 bfloat16 | 0.03125 | tileops | 55.608 | 150.890% | +60.890 |
| `llama-405b-prefill-float16` | eps=1e-06 · normalized_shape=[16384] · output 2048×16384 float16 · weight 16384 float16 · x 2048×16384 float16 | 0.003906 | tileops | 55.550 | 151.047% | +61.047 |
| `llama-70b-decode-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 1×8192 bfloat16 · weight 8192 bfloat16 · x 1×8192 bfloat16 | 0 | tileops | 1.811 | 1.697% | -88.303 |
| `llama-70b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 2048×8192 bfloat16 · weight 8192 bfloat16 · x 2048×8192 bfloat16 | 0.01562 | tileops | 25.863 | 162.213% | +72.213 |
| `llama-70b-prefill-float16` | eps=1e-06 · normalized_shape=[8192] · output 2048×8192 float16 · weight 8192 float16 · x 2048×8192 float16 | 0.001953 | tileops | 25.956 | 161.632% | +71.632 |
| `qk-norm-head-bfloat16` | normalized_shape=[128] · output 4×2048×128 bfloat16 · x 4×2048×128 bfloat16 | 0.003906 | tileops | 5.252 | 49.918% | -40.082 |
| `quack-throughput-1024-bfloat16` | eps=1e-06 · normalized_shape=[1024] · output 32768×1024 bfloat16 · weight 1024 bfloat16 · x 32768×1024 bfloat16 | 0.01562 | tileops | 56.025 | 149.732% | +59.732 |
| `quack-throughput-1024-float16` | eps=1e-06 · normalized_shape=[1024] · output 32768×1024 float16 · weight 1024 float16 · x 32768×1024 float16 | 0.003906 | tileops | 56.148 | 149.405% | +59.405 |
| `quack-throughput-131072-bfloat16` | eps=1e-06 · normalized_shape=[131072] · output 16384×131072 bfloat16 · weight 131072 bfloat16 · x 16384×131072 bfloat16 | 0.0625 | tileops | 5935.570 | 90.453% | +0.453 |
| `quack-throughput-131072-float16` | eps=1e-06 · normalized_shape=[131072] · output 16384×131072 float16 · weight 131072 float16 · x 16384×131072 float16 | 0.007812 | tileops | 5931.673 | 90.512% | +0.512 |
| `quack-throughput-16384-bfloat16` | eps=1e-06 · normalized_shape=[16384] · output 32768×16384 bfloat16 · weight 16384 bfloat16 · x 32768×16384 bfloat16 | 0.0625 | tileops | 1438.983 | 93.274% | +3.274 |
| `quack-throughput-16384-float16` | eps=1e-06 · normalized_shape=[16384] · output 32768×16384 float16 · weight 16384 float16 · x 32768×16384 float16 | 0.007812 | tileops | 1437.775 | 93.352% | +3.352 |
| `quack-throughput-2048-bfloat16` | eps=1e-06 · normalized_shape=[2048] · output 32768×2048 bfloat16 · weight 2048 bfloat16 · x 32768×2048 bfloat16 | 0.03125 | tileops | 138.214 | 121.388% | +31.388 |
| `quack-throughput-2048-float16` | eps=1e-06 · normalized_shape=[2048] · output 32768×2048 float16 · weight 2048 float16 · x 32768×2048 float16 | 0.003906 | tileops | 137.805 | 121.748% | +31.748 |
| `quack-throughput-256-bfloat16` | eps=1e-06 · normalized_shape=[256] · output 32768×256 bfloat16 · weight 256 bfloat16 · x 32768×256 bfloat16 | 0.03125 | tileops | 14.326 | 146.389% | +56.389 |
| `quack-throughput-256-float16` | eps=1e-06 · normalized_shape=[256] · output 32768×256 float16 · weight 256 float16 · x 32768×256 float16 | 0.003906 | tileops | 14.238 | 147.294% | +57.294 |
| `quack-throughput-262144-bfloat16` | eps=1e-06 · normalized_shape=[262144] · output 8192×262144 bfloat16 · weight 262144 bfloat16 · x 8192×262144 bfloat16 | 0.0625 | tileops | 5972.205 | 89.900% | -0.100 |
| `quack-throughput-262144-float16` | eps=1e-06 · normalized_shape=[262144] · output 8192×262144 float16 · weight 262144 float16 · x 8192×262144 float16 | 0.007812 | tileops | 5980.971 | 89.769% | -0.231 |
| `quack-throughput-32768-bfloat16` | eps=1e-06 · normalized_shape=[32768] · output 32768×32768 bfloat16 · weight 32768 bfloat16 · x 32768×32768 bfloat16 | 0.0625 | tileops | 2913.671 | 92.131% | +2.131 |
| `quack-throughput-32768-float16` | eps=1e-06 · normalized_shape=[32768] · output 32768×32768 float16 · weight 32768 float16 · x 32768×32768 float16 | 0.007812 | tileops | 2914.517 | 92.104% | +2.104 |
| `quack-throughput-4096-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 32768×4096 bfloat16 · weight 4096 bfloat16 · x 32768×4096 bfloat16 | 0.01562 | tileops | 327.174 | 102.560% | +12.560 |
| `quack-throughput-4096-float16` | eps=1e-06 · normalized_shape=[4096] · output 32768×4096 float16 · weight 4096 float16 · x 32768×4096 float16 | 0.003906 | tileops | 327.044 | 102.601% | +12.601 |
| `quack-throughput-512-bfloat16` | eps=1e-06 · normalized_shape=[512] · output 32768×512 bfloat16 · weight 512 bfloat16 · x 32768×512 bfloat16 | 0.01562 | tileops | 25.698 | 163.215% | +73.215 |
| `quack-throughput-512-float16` | eps=1e-06 · normalized_shape=[512] · output 32768×512 float16 · weight 512 float16 · x 32768×512 float16 | 0.003906 | tileops | 25.933 | 161.741% | +71.741 |
| `quack-throughput-65536-bfloat16` | eps=1e-06 · normalized_shape=[65536] · output 32768×65536 bfloat16 · weight 65536 bfloat16 · x 32768×65536 bfloat16 | 0.0625 | tileops | 5908.805 | 90.861% | +0.861 |
| `quack-throughput-65536-float16` | eps=1e-06 · normalized_shape=[65536] · output 32768×65536 float16 · weight 65536 float16 · x 32768×65536 float16 | 0.007812 | tileops | 5904.111 | 90.933% | +0.933 |
| `quack-throughput-8192-bfloat16` | eps=1e-06 · normalized_shape=[8192] · output 32768×8192 bfloat16 · weight 8192 bfloat16 · x 32768×8192 bfloat16 | 0.03125 | tileops | 699.517 | 95.937% | +5.937 |
| `quack-throughput-8192-float16` | eps=1e-06 · normalized_shape=[8192] · output 32768×8192 float16 · weight 8192 float16 · x 32768×8192 float16 | 0.003906 | tileops | 698.570 | 96.067% | +6.067 |
| `qwen3-8b-qk-norm-decode-bfloat16` | eps=1e-06 · normalized_shape=[128] · output 1×32×128 bfloat16 · weight 128 bfloat16 · x 1×32×128 bfloat16 | 0 | tileops | 1.913 | 0.544% | -89.456 |

### Llama 8B · 性能已测 3/3 · MBU 99.379%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 1×4096 bfloat16 · weight 4096 bfloat16 · x 1×4096 bfloat16 | 0 | tileops | 2.144 | 0.716% | -89.284 |
| `llama-8b-prefill-bfloat16` | eps=1e-06 · normalized_shape=[4096] · output 2048×4096 bfloat16 · weight 4096 bfloat16 · x 2048×4096 bfloat16 | 0.01562 | tileops | 14.289 | 146.806% | +56.806 |
| `llama-8b-prefill-float16` | eps=1e-06 · normalized_shape=[4096] · output 2048×4096 float16 · weight 4096 float16 · x 2048×4096 float16 | 0.003906 | tileops | 13.927 | 150.613% | +60.613 |

## 提交者的分析与经验

### 优化原理

RMSNorm 是访存受限算子。当前实现先做一遍融合：每行输入只从 GM 读一次，在 UB 内完成平方和、求逆和归一化后写回输出，并把权重驻留在片上复用，避免朴素两遍实现多读一遍输入。在此基础上，原先把网格固定写成 64 个块；本卡实际只有 56 个向量核，64 块会多出一波尾块。候选改为从驱动查询实际向量核数（`get_num_vector_cores()`），让 resident、grouped-inverse、in-place、宽 SIMD 主路径以及 fallback 网格都按 56 核发射，去掉第二波尾块，同时保持 UB 行块、16-bit 打包和双缓冲流水。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，使用 `environment.json` 同一环境与 `development-only-unlocked` 口径（每例预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集），复测全部 34 个官方用例：34/34 正确性通过，逐例输出检查覆盖完整（例如 `llama-8b-prefill-float16` 最大绝对误差 0.00390625，`quack-throughput-65536-bfloat16` 最大绝对误差 0.0625）。34 例等权平均 MBU 为 **105.618%**，平均逐例耗时 1384.78 µs，超过 90% 目标。

代表性用例：大工作集 `quack-throughput-65536-bfloat16` 5908.80 µs、MBU 90.86%，`quack-throughput-262144-float16` 5980.97 µs、MBU 89.77%；中等工作集 `llama-8b-prefill-float16` 13.93 µs、MBU 150.61%；小规模解码 `llama-8b-decode-bfloat16` 2.14 µs、MBU 0.72%，主要受固定启动开销限制。与调优前同口径 34 例记录相比，平均 MBU 从约 77.2% 提升到约 106.2%，平均耗时从 1767 µs 降到 1385 µs。

### 局限与回退

MBU 超过 100% 不等于 HBM 带宽超过 1.6 TB/s：`bytes` 采用算子声明字节，小、中工作集时输出写回可部分留在 128 MiB L2 中，计时窗口结束时尚未全部写入 HBM；同时实际 1:1 拷贝地板约为 1.49～1.51 TB/s，低于名义 1.6 TB/s。大工作集用例（工作集 ≥0.6 GB）的均值约 92%，已贴近拷贝地板。小批量 decode 用例的声明字节很小，固定启动开销使单例 MBU 很低，这是用例形状本身的限制。本次计时未锁频，宿主机独占情况未核实；若新改动出现异常，保留原正式实现作为回退。

### 下一步

保持当前 56 核发射实现，不再围绕单个小用例做微调。等待维护者按正式锁频协议复测全部 34 例，并核对 `environment.json` 中 CANN 9.2.0 环境、源码指纹与逐例记录的一致性；若后续切换到 OpenTileIR 路线，再在新的工具链上重新验证同一批用例。

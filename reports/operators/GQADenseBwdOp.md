# GQADenseBwdOp

[项目进度](../README.md) · [提交材料 48387760](https://github.com/Teeeio/advanced_compiler_agent/tree/483877606af923103140cb09fe6621498634ecb5/operators/GQADenseBwdOp/submission) · 2026-12-31

[![GQADenseBwdOp · MFU 与用例覆盖](../versions/GQADenseBwdOp/483877606af923103140cb09fe6621498634ecb5.svg)](../versions/GQADenseBwdOp/483877606af923103140cb09fe6621498634ecb5.svg)

**自动摘录**　本轮　对 QKᵀ、dO Vᵀ 和三个梯度矩阵乘统一调整分块，保持按 KV 头合并查询头的归约方式 · 下一步　按团队指定版本复测并补齐其余用例

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 待技术复核** · 负责人 liqianrui · OpenTileIR

**本轮验证**　共 16 例，正确性通过 2 例，待验证 14 例。

尚无性能实测，无法计算 16 例的平均 MFU。

**下一步**　按团队指定版本复测并补齐其余用例。先对短序列拆分计时，尝试融合分数重算和梯度计算，减少 S、dP、P 和 dS 的全局内存读写，再覆盖长序列和 MHA。

**提交说明**　对 QKᵀ、dO Vᵀ 和三个梯度矩阵乘统一调整分块，保持按 KV 头合并查询头的归约方式。950PR 已按清单种子验证 2/16 例的全部输出。性能对照仅作调优参考。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 8 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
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

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0625 | 正确性通过 | — | — | — |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.007812 | 正确性通过 | — | — | — |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### GQADenseBwdOp · Triton + OpenTileIR

### 优化原理

对 QKᵀ、dO Vᵀ 和三个梯度矩阵乘统一调整分块，保持按 KV 头合并查询头的归约方式。 原实现固定使用 32×32×32。M、N、K 均为 64 的倍数时，采用 64×64×64，使 K 方向的循环次数减半并增加块内数据复用。若按 64×64 切分后输出块少于 28 个，采用 32×64×64，保留更多并行工作。累加保持 FP32。

### 实测结果

正式提交的 S2 记录来自单文件候选，在 950PR 上按清单种子验证 dQ、dK、dV。共通过 2/16 例，其余 14 例未测。没有 S3 计分结果。

下表为拆分单文件前的独立开发对照。以 [opentile-seven a727dc1](https://github.com/theBei/opentile-seven/tree/a727dc1f5442c85b4f8971f32b74a1ae204b33cf) 为基线，优化版仅改变矩阵乘分块和调用路径。每组同卡、同输入，先检查输出再计时。预热 3 次，采样 15 次，每次计时前用 PyTorch 写入 1 GiB，按设备忙碌区间并集求算术平均。按官方算量、声明字节数、378.4704 TFLOP/s 和 1.6 TB/s 折算。

| 用例 | 设备耗时 μs | 加速比 | MFU | MBU |
|---|---:|---:|---:|---:|
| llama-8b-short-bfloat16 | 6967.42 → 2930.96 | 2.38× | 0.814% → 1.936% | 0.755% → 1.794% |
| llama-8b-short-float16 | 7003.64 → 2933.95 | 2.39× | 0.810% → 1.934% | 0.751% → 1.793% |

<details>
<summary>开发对照的逐次耗时</summary>

- llama-8b-short-bfloat16，种子 295450311，基线（μs） 6967.236, 6957.169, 6974.452, 6974.899, 6964.747, 6960.762, 6972.370, 6990.360, 6964.757, 6961.426, 6961.233, 6952.760, 6970.127, 6968.878, 6970.136
- llama-8b-short-bfloat16，种子 295450311，优化（μs） 2934.143, 2924.489, 2932.651, 2929.238, 2933.416, 2934.036, 2927.010, 2930.891, 2930.635, 2923.732, 2940.202, 2929.640, 2935.262, 2925.562, 2933.429
- llama-8b-short-float16，种子 2356928555，基线（μs） 6990.309, 7011.338, 6996.049, 7001.620, 6998.716, 7006.247, 6995.012, 6992.313, 6995.251, 7021.938, 7004.045, 6996.089, 7013.028, 7005.880, 7026.707
- llama-8b-short-float16，种子 2356928555，优化（μs） 2935.727, 2933.510, 2936.652, 2933.827, 2931.745, 2930.028, 2932.315, 2930.152, 2936.124, 2939.671, 2935.045, 2930.438, 2930.612, 2935.023, 2938.361

</details>

### 局限与回退

仅覆盖两例，均观察到加速。其他形状的收益未验证，非对齐维度继续走原分块。28 是本轮启发式阈值，尚未逐形状寻优。开发对照的种子和软件版本与团队 S3 协议有差异，未计入 results.jsonl。尚缺全量测试、同输入 GPU 参考、三轮精度和正式独占计时证据。

### 下一步

先对短序列拆分计时，尝试融合分数重算和梯度计算，减少 S、dP、P 和 dS 的全局内存读写，再覆盖长序列和 MHA。 先在指定环境重测同一对照，验证全部输出，比较设备耗时与 MFU，并检查剩余形状是否回退。

# DSADenseFwdOp

[项目进度](../README.md) · [提交材料 91b3b4be](https://github.com/Teeeio/advanced_compiler_agent/tree/91b3b4bef393b16550458b3d2eac2f538118409d/operators/DSADenseFwdOp/submission) · 2026-12-29

[![DSADenseFwdOp · MFU 与用例覆盖](../versions/DSADenseFwdOp/91b3b4bef393b16550458b3d2eac2f538118409d.svg)](../versions/DSADenseFwdOp/91b3b4bef393b16550458b3d2eac2f538118409d.svg)

**自动摘录**　本轮　AscendNPU-IR 现有最优版（12-15 第三轮，dsa_decode.py）：128-head… · 下一步　在合规 950PR 环境用官方 runner 对 17 例（先 ds-v32-kv2k-bfloat16…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 17 例待验证，尚无正确性或性能结论。

**下一步**　在合规 950PR 环境用官方 runner 对 17 例（先 ds-v32-kv2k-bfloat16、mla-d576-h128-kv8k-bfloat16）执行 --verify-only 和 3/15/1 GiB 计时，按新峰值复算 MFU，再决定 S3 或 S4。

**提交说明**　AscendNPU-IR 现有最优版（12-15 第三轮，dsa_decode.py）：128-head shared-tile、跨 KV block 两段式软流水、finalize、maskless softmax、padding 满块跳过、d576 ping-pong PV。历史开发口径 17 例 MFU cont 50.96% / events 49.34%（旧峰值 299.27 TOp/s；折算到新峰值 378.4704 TOp/s 约 40.3%，未达 50%）。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3.2 · 共 4 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-kv2k-bfloat16` | dim_tail=64 · indices 1×1024×1×2048 int32 · is_causal=True · kv 1×2048×1×576 bfloat16 · o 1×1024×128×512 bfloat16 · q 1×1024×128×576 bfloat16 · q_start_index_s=1024 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv2k-float16` | dim_tail=64 · indices 1×1024×1×2048 int32 · is_causal=True · kv 1×2048×1×576 float16 · o 1×1024×128×512 float16 · q 1×1024×128×576 float16 · q_start_index_s=1024 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv4k-bfloat16` | dim_tail=64 · indices 1×512×1×1024 int32 · is_causal=True · kv 1×4096×1×576 bfloat16 · o 1×512×128×512 bfloat16 · q 1×512×128×576 bfloat16 · q_start_index_s=512 · stride_kv=1 | — | 未提交 | — | — | — |
| `ds-v32-kv4k-float16` | dim_tail=64 · indices 1×512×1×1024 int32 · is_causal=True · kv 1×4096×1×576 float16 · o 1×512×128×512 float16 · q 1×512×128×576 float16 · q_start_index_s=512 · stride_kv=1 | — | 未提交 | — | — | — |

### 通用场景 · 共 13 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mla-d512-h128-kv32k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×32768×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv48k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×49152×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=45056 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv64k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×65536×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h128-kv8k-bfloat16` | dim_tail=0 · indices 1×4096×1×1024 int32 · is_causal=True · kv 1×8192×1×512 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×512 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv32k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×32768×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv48k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×49152×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=45056 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv64k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×65536×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d512-h64-kv8k-bfloat16` | dim_tail=0 · indices 1×4096×1×512 int32 · is_causal=True · kv 1×8192×1×512 bfloat16 · o 1×4096×64×512 bfloat16 · q 1×4096×64×512 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv128k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×131072×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=126976 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv32k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×32768×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=28672 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv64k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×65536×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=61440 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv8k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×8192×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=4096 · stride_kv=1 | — | 未提交 | — | — | — |
| `mla-d576-h128-kv96k-bfloat16` | dim_tail=64 · indices 1×4096×1×2048 int32 · is_causal=True · kv 1×98304×1×576 bfloat16 · o 1×4096×128×512 bfloat16 · q 1×4096×128×576 bfloat16 · q_start_index_s=94208 · stride_kv=1 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`DSADenseFwdOp` 是稀疏 MLA decode（官方 runner 注册名 `DSADecodeWithKVCacheFwdOp`，17 例）。核心路径：按 top-k 槽位 gather KV 行，每 128 槽做 ND→NZ scatter 送 L1，QK/PV 用显式 L0A/L0B 的 Cube GEMM；softmax mask 由 `indices` 在 UB 现算，不再需要整条 `S_kv` bias；跨 KV block 做两段式软流水（`step<blocks` 做 gather+QK+softmax，`step>0` 做 PV+accumulate）。H=128 的 13/17 例使用 128-head shared-tile：同一 query row 的 128 heads 合并为一个 task，KV gather/scatter 与 MTE2/MTE3 工作量减半、Cube GEMM 升到 M=128，并配合 finalize 融合、`prepare_inv` 预计算倒数、`MASK_FLOOR=-3e38` 的 maskless softmax、padding 满块跳过（host `indices.reshape(...,128).amin(-1)` 生成 `block_min`）和 d576 的 N=64 ping-pong PV。

### 实测结果

历史开发口径（旧峰值 299.27 TOp/s，cont/events 中位数，卡 2 空闲，13/15 至 17 例，12-15 第三轮）：17 例平均 MFU **50.96% (cont) / 49.34% (events)**、MBU cont 10.33%。代表用例 `mla-d576-h128-kv8k-bfloat16` 13.29 ms / 58.90%，`ds-v32-kv2k-bfloat16` 2.65 ms / 55.40%，`mla-d512-h128-kv8k-bfloat16` 6.59 ms / 55.93%。对照版本：12-11 dense Cube 约 2.55%，12-15 第一轮 33.19%，第二轮 40.46%，最终 50.96%。正确性 17/17 与 PyTorch 参考全量比对通过（worst max_abs 3.906e-3），`pytest tests/ops/test_dsa_decode.py` 6 passed / 4 skipped。按新峰值 378.4704 TOp/s 折算旧时延仅约 40.3%，是估算不是复测。

### 局限与回退

- 旧口径下 6/17 例低于 50%：kv4k ×2 为 49.42–49.55%（半空块 + host `amin` 开销 ~7 µs/call），h64 ×4 为 40.77–43.16%（KV gather 不能跨 head tile 复用）。
- 未过 50% 的形状保留通用 kernel 回退；H=128 且可能跳块的形状才启用 `block_min` 跳过，其余零 host 开销。
- 本轮候选文件使用旧 `_kernels` 命名空间，接入新仓 `TileOps-ascend950` 官方 runner 前需要路径/注册适配；未做新 3/15/1 GiB 协议复测，因此不能申报 S4。

### 下一步

先在合规环境跑官方 `--verify-only` 覆盖 17 例，再用官方协议测 `ds-v32-kv2k-bfloat16` 与 `mla-d576-h128-kv8k-bfloat16` 确认新口径 MFU；若仍低于 50%，优先优化 h64 的 KV gather 复用手法与 kv4k 的 host `amin` 开销。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

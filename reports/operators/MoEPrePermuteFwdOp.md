# MoEPrePermuteFwdOp

[项目进度](../README.md) · [提交材料 a8de32d4](https://github.com/Teeeio/advanced_compiler_agent/tree/a8de32d4c6ab79f5e154fc798343b04006662f4c/operators/MoEPrePermuteFwdOp/submission) · 2026-12-31

[![MoEPrePermuteFwdOp · MBU 与用例覆盖](../versions/MoEPrePermuteFwdOp/a8de32d4c6ab79f5e154fc798343b04006662f4c.svg)](../versions/MoEPrePermuteFwdOp/a8de32d4c6ab79f5e154fc798343b04006662f4c.svg)

**自动摘录**　本轮　MoEPrePermuteFwdOp 官方 7 例（7 例实测、verify 通过，0 例失败/未测）：官方… · 下一步　继续优化主瓶颈；本机无 clock-config，待锁频窗口复测；未测用例视优先级补充

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 待技术复核** · 负责人 duanyingjun · AscendNPU-IR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 22.330%**，距 90% 目标还差 67.670 个百分点。

已测 7 例中，0 例的 MBU 达到 90%。最低的两例依次为 `decode-t32-bfloat16`（0.754%）、`decode-t32-float16`（0.795%）。

**下一步**　继续优化主瓶颈；本机无 clock-config，待锁频窗口复测；未测用例视优先级补充。

**提交说明**　MoEPrePermuteFwdOp 官方 7 例（7 例实测、verify 通过，0 例失败/未测）：官方 950PR 开发环境 py3.12.9/torch2.13.0+cpu/torch_npu2.13.0.rc1/TileLang0.1.15，3/15/1GiB，未锁频；主指标MBU 等权均值 22.33%（目标 90%）。

[本路线历史最佳 22.330%](https://github.com/Teeeio/advanced_compiler_agent/commit/a8de32d4c6ab79f5e154fc798343b04006662f4c)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 4.182%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-t32-bfloat16` | expert_input 64×128 bfloat16 · hidden_states 32×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 4 int32 · local_expert_ids 32×2 int32 · num_local_experts=4 | 0 | ascend | 2.080 | 0.754% | -89.246 |
| `decode-t32-float16` | expert_input 64×128 float16 · hidden_states 32×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 4 int32 · local_expert_ids 32×2 int32 · num_local_experts=4 | 0 | ascend | 1.974 | 0.795% | -89.205 |
| `prefill-t512-bfloat16` | expert_input 1024×128 bfloat16 · hidden_states 512×128 bfloat16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 4 int32 · local_expert_ids 512×2 int32 · num_local_experts=4 | 0 | ascend | 3.254 | 7.710% | -82.290 |
| `prefill-t512-float16` | expert_input 1024×128 float16 · hidden_states 512×128 float16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 4 int32 · local_expert_ids 512×2 int32 · num_local_experts=4 | 0 | ascend | 3.359 | 7.469% | -82.531 |

### DeepSeek-V3 · 性能已测 2/2 · MBU 69.176%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-ep8-t100-bfloat16` | expert_input 800×7168 bfloat16 · hidden_states 100×7168 bfloat16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · local_expert_ids 100×8 int32 · num_local_experts=32 | 0 | ascend | 11.813 | 68.300% | -21.700 |
| `ds-v3-ep8-t100-float16` | expert_input 800×7168 float16 · hidden_states 100×7168 float16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · local_expert_ids 100×8 int32 · num_local_experts=32 | 0 | ascend | 11.517 | 70.051% | -19.949 |

### Qwen3-30B · 性能已测 1/1 · MBU 1.229%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-b1-bfloat16` | expert_input 8×2048 bfloat16 · hidden_states 1×2048 bfloat16 · inverse_indices 8 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 16 int32 · local_expert_ids 1×8 int32 · num_local_experts=16 | 0 | ascend | 1.882 | 1.229% | -88.771 |

## 提交者的分析与经验

### 优化原理

`MoEPrePermuteFwdOp` 是 MoE 路由前的纯搬运/gather-scatter（manifest flops=0，MFU 无定义，只看 MBU/时延）。当前 12-02 版对 `pre_permute.py` 做了 kernel 侧合并/向量化以降低每次调用设备时间与重复搬运：ds-v3-t100 的 kernel 搬 12.9 MB 用时 9.35 µs，约 1.38 TB/s（设备 MBU 88–92%），prefill 设备相对库内 2.34×、高带宽 ds 1.16×、decode 1.19×；host 每调用由 28.47 µs 降到 27.45 µs。

### 实测结果

历史开发口径（旧峰值 1.586 TB/s，bench5 7/7 verified，卡 7，12-02）：框架 average MBU events **6.42%** / cont **8.81%**；带宽型用例 `ds-v3-ep8-t100-float16` 24.77% / 29.67%（events/cont）。设备口径 kernel `ds-v3-t100` 9.35 µs / 12.9 MB ≈ 1.38 TB/s → **设备 MBU 88–92%**。对照库内：设备 prefill 2.34×、ds 1.16×、decode 1.19×；host 28.47→27.45 µs。正确性：pytest 28 passed，bench 7/7 verified。

### 局限与回退

- 框架读数被 host 派发地板（27.45 µs）限制，7 例平均 MBU 无法到 90%；纯搬运算子需要减少 host 侧 Python/launch 开销才能提升平均值。
- 设备 MBU 88–92% 已接近 1.6 TB/s HBM 上限；16 个官方用例中有多个小 t 用例（decode/t32）带宽利用率天然低。
- 本算子 flops=0，按旧 MFU 口径无意义；新 catalog 已按 MBU 统计。尚未按新 3/15/1 GiB 协议复测。

### 下一步

用官方 runner 对 `decode-t32-bfloat16`、`prefill-t512-bfloat16`、`ds-v3-ep8-t100-float16` 做 verify + 计时；评估用 C++/图捕获降低 host 派发是否在验收边界内，否则按计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

# MLAVarlenBwdOp

[项目进度](../README.md) · [提交材料 ee9aad32](https://github.com/Teeeio/advanced_compiler_agent/tree/ee9aad327dcd305b3fe4bcad64f314f0c6f65b45/operators/MLAVarlenBwdOp/submission) · 2026-12-31

[![MLAVarlenBwdOp · MBU 与用例覆盖](../versions/MLAVarlenBwdOp/ee9aad327dcd305b3fe4bcad64f314f0c6f65b45.svg)](../versions/MLAVarlenBwdOp/ee9aad327dcd305b3fe4bcad64f314f0c6f65b45.svg)

**自动摘录**　本轮　OpenTileIR/Triton 迁移实现，官方 4/4 verify 全输出 PASS（本提交为 S2… · 下一步　按仓库协议补测四例并升级 S3；继续评估 dq 与 dkdv 分块与同步开销

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 yihuace · OpenTileIR

**本轮验证**　共 4 例，正确性通过 4 例。

尚无性能实测，无法计算 4 例的平均 MBU。

**下一步**　按仓库协议补测四例并升级 S3；继续评估 dq 与 dkdv 分块与同步开销。

**提交说明**　OpenTileIR/Triton 迁移实现，官方 4/4 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 2.728%、MFU 21.319%，未按仓库 3/15/1GiB 协议采集，不宣称达标。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-8x4k-bfloat16` | cu_seqlens_kv 9 int32 · cu_seqlens_q 9 int32 · dk 32768×128×192 bfloat16 · do 32768×128×128 bfloat16 · dq 32768×128×192 bfloat16 · dv 32768×128×128 bfloat16 · is_causal=True · k 32768×128×192 bfloat16 · lse 128×32768 float32 · o 32768×128×128 bfloat16 · q 32768×128×192 bfloat16 · v 32768×128×128 bfloat16 · validate_inputs=False | 0.03125 | 正确性通过 | — | — | — |
| `ds-v3-8x4k-float16` | cu_seqlens_kv 9 int32 · cu_seqlens_q 9 int32 · dk 32768×128×192 float16 · do 32768×128×128 float16 · dq 32768×128×192 float16 · dv 32768×128×128 float16 · is_causal=True · k 32768×128×192 float16 · lse 128×32768 float32 · o 32768×128×128 float16 · q 32768×128×192 float16 · v 32768×128×128 float16 · validate_inputs=False | 0.003906 | 正确性通过 | — | — | — |
| `ds-v3-mixed-bfloat16` | cu_seqlens_kv 7 int32 · cu_seqlens_q 7 int32 · dk 32256×128×192 bfloat16 · do 32256×128×128 bfloat16 · dq 32256×128×192 bfloat16 · dv 32256×128×128 bfloat16 · is_causal=True · k 32256×128×192 bfloat16 · lse 128×32256 float32 · o 32256×128×128 bfloat16 · q 32256×128×192 bfloat16 · v 32256×128×128 bfloat16 · validate_inputs=False | 0.03125 | 正确性通过 | — | — | — |

### Kimi K2 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-4x8k-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · dk 32768×64×192 bfloat16 · do 32768×64×128 bfloat16 · dq 32768×64×192 bfloat16 · dv 32768×64×128 bfloat16 · is_causal=True · k 32768×64×192 bfloat16 · lse 64×32768 float32 · o 32768×64×128 bfloat16 · q 32768×64×192 bfloat16 · v 32768×64×128 bfloat16 · validate_inputs=False | 0.03125 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### MLAVarlenBwdOp · OpenTileIR 经验

### 优化原理

采用 Triton 实现 MLA varlen backward 的 dq 与 dkdv 路径，通过 causal skip 跳过不可见块，并用 D buffer 降低反向归约的重复读写。

### 实测结果

官方四例 `ds-v3-8x4k-bfloat16`、`ds-v3-8x4k-float16`、`ds-v3-mixed-bfloat16`、`kimi-k2-4x8k-bfloat16` 通过 Verify 全输出检查。本地开发口径均值 MBU 2.728%、MFU 21.319%，尚未按仓库协议采集。

### 局限与回退

长序列反向耗时仍高，MBU 距 90% 目标远；进一步 tile/num_stages 实验没有稳定收益，保留当前实现。

### 下一步

按仓库协议采集四例并升级 S3，继续分析 dq 与 dkdv 两条 kernel 的耗时占比。

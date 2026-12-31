# NSAVarlenFwdOp

[项目进度](../README.md) · [提交材料 880b1aed](https://github.com/Teeeio/advanced_compiler_agent/tree/880b1aed83ef16ebeb8e9531f46b96cdcb070e79/operators/NSAVarlenFwdOp/submission) · 2026-12-31

[![NSAVarlenFwdOp · MBU 与用例覆盖](../versions/NSAVarlenFwdOp/880b1aed83ef16ebeb8e9531f46b96cdcb070e79.svg)](../versions/NSAVarlenFwdOp/880b1aed83ef16ebeb8e9531f46b96cdcb070e79.svg)

**自动摘录**　本轮　按负责人安排更新 OpenTileIR 提交，覆盖原 fanfangfei 快照，旧版本保留在 Git 历史 · 下一步　按仓库 3 预热、15 采样、1 GiB flush 协议补测四例并升级 S3；继续评估 head 分组…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 guoyihua · OpenTileIR

**本轮验证**　共 4 例，正确性通过 4 例。

尚无性能实测，无法计算 4 例的平均 MBU。

**下一步**　按仓库 3 预热、15 采样、1 GiB flush 协议补测四例并升级 S3；继续评估 head 分组、动态 selected 循环与稀疏块加载。

**提交说明**　本算子负责人为 guoyihua；按负责人安排更新 OpenTileIR 提交，覆盖原 fanfangfei 快照，旧版本保留在 Git 历史。OpenTileIR/Triton 当前实现，官方 4/4 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 0.931%、MFU 0.242%，尚未按仓库 3/15/1GiB 协议采集，不宣称达标。

[本路线历史最佳 5.319%](https://github.com/Teeeio/advanced_compiler_agent/commit/ee516a18a67618cfcd5c93a65e43f790d542dacb)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 4 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-2x4k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×4 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 3 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.0004883 | 正确性通过 | — | — | — |
| `prefill-4x2k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×1 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 5 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.0009766 | 正确性通过 | — | — | — |
| `prefill-noncausal-2x4k-float16` | block_counts 8190×1 int32 · block_indices 8190×1×4 int32 · block_size=32 · is_causal=False · k 8190×1×64 float16 · o_slc 8190×16×64 float16 · offsets 3 int32 · q 8190×16×64 float16 · scale=0.1 · token_indices 8190×2 int32 · v 8190×1×64 float16 | 0.0004883 | 正确性通过 | — | — | — |
| `prefill-ragged-bfloat16` | block_counts 1024×2 int32 · block_indices 1024×2×8 int32 · block_size=32 · is_causal=True · k 1024×2×128 bfloat16 · o_slc 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v 1024×2×128 bfloat16 | 0.003906 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### NSAVarlenFwdOp · OpenTileIR 经验

### 优化原理

当前实现使用 Triton 内核处理 packed varlen 稀疏块 attention；通过 head 分组和运行时动态 selected 循环减少重复调度与小 T 用例开销。

### 实测结果

官方 `prefill-4x2k-float16`、`prefill-2x4k-float16`、`prefill-noncausal-2x4k-float16`、`prefill-ragged-bfloat16` 四例通过 Verify 全输出检查。本地开发口径平均 MBU 0.931%、MFU 0.242%；本提交仅记录 S2 正确性证据，未按仓库协议采集性能。

### 局限与回退

四例在开发口径下距离 50% 目标仍有差距；曾尝试 MIX tl.dot 分组方案但运行时同步失败，保留当前可验证实现。本算子负责人为 guoyihua；原仓库 OpenTileIR 版本保留在 Git 历史中，本次按负责人安排覆盖。

### 下一步

按仓库协议补测四例并升级 S3，继续评估 head 分组、动态循环与块加载开销。

# MHADecodePagedWithKVCacheFwdOp

[项目进度](../README.md) · [提交材料 121e3c1d](https://github.com/Teeeio/advanced_compiler_agent/tree/121e3c1ddd66be03d964292b23ab831a50f2873e/operators/MHADecodePagedWithKVCacheFwdOp/submission) · 2026-12-30

[![MHADecodePagedWithKVCacheFwdOp · MBU 与用例覆盖](../versions/MHADecodePagedWithKVCacheFwdOp/121e3c1ddd66be03d964292b23ab831a50f2873e.svg)](../versions/MHADecodePagedWithKVCacheFwdOp/121e3c1ddd66be03d964292b23ab831a50f2873e.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：Triton paged decode 实现，含… · 下一步　按官方 runner 对 7 例做 verify 与 3/15/1GiB 计时，补齐…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 7 例待验证，尚无正确性或性能结论。

**下一步**　按官方 runner 对 7 例做 verify 与 3/15/1GiB 计时，补齐 environment.json/results.jsonl；重点检查 opt-1.3b-b1-float16、opt-1.3b-b16-float16、serving-kv1k-float16，再评估 split 参数与 head-block 组合。

**提交说明**　切换到 OpenTileIR 候选（S1）：Triton paged decode 实现，含 split-KV+combine、HEAD_BLOCK=4/8、BLOCK_N 自适应与延后 V 加载。本地开发阶段 7 例 verify 通过，Stage 4 相对基线约 -24% 到 -70%；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 7 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `opt-1.3b-b1-float16` | block_table 1×16 int32 · is_causal=False · k 2048×32×64 float16 · o 1×1×32×64 float16 · page_size=128 · q 1×1×32×64 float16 · real_seqlen_kv 1 int32 · v 2048×32×64 float16 | — | 未提交 | — | — | — |
| `opt-1.3b-b16-float16` | block_table 16×16 int32 · is_causal=False · k 32768×32×64 float16 · o 16×1×32×64 float16 · page_size=128 · q 16×1×32×64 float16 · real_seqlen_kv 16 int32 · v 32768×32×64 float16 | — | 未提交 | — | — | — |
| `serving-b2-float16` | block_table 2×4 int32 · is_causal=False · k 1024×8×64 float16 · o 2×1×8×64 float16 · page_size=256 · q 2×1×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |
| `serving-kv1k-float16` | block_table 1×4 int32 · is_causal=False · k 1024×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |
| `serving-kv512-float16` | block_table 1×2 int32 · is_causal=False · k 512×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 512×8×64 float16 | — | 未提交 | — | — | — |
| `serving-p128-float16` | block_table 1×4 int32 · is_causal=False · k 512×16×128 float16 · o 1×1×16×128 float16 · page_size=128 · q 1×1×16×128 float16 · real_seqlen_kv 1 int32 · v 512×16×128 float16 | — | 未提交 | — | — | — |
| `speculative-decode-float16` | block_table 2×4 int32 · is_causal=True · k 1024×8×64 float16 · o 2×4×8×64 float16 · page_size=256 · q 2×4×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

MHADecodePagedWithKVCacheFwdOp 按 block_table 从 paged KV cache 读取有效 KV 并做 online softmax。OpenTileIR 初始实现每个 program 负责一个 (b,i,h)；Stage 4 对小并行度 case 采用 split-KV + combine 两阶段合并 softmax，对大 head case 使用 HEAD_BLOCK=4/8 合并同一物理行的多 head K/V 读取，并把 V 加载延后到 score/softmax 之后以降低峰值 live tile。

### 实测结果

本地开发验证 7/7 PASS（官方 verify 函数，1/1 输出检查，max_abs_err ≤3.05e-5）。本地 Stage 4 final 相对初版：serving-kv512-float16 43.086→16.395 µs，serving-kv1k-float16 83.517→25.302 µs，serving-p128-float16 45.177→25.783 µs，serving-b2-float16 81.871→50.372 µs，speculative-decode-float16 156.675→112.077 µs，opt-1.3b-b1-float16 162.738→123.359 µs，opt-1.3b-b16-float16 1595.760→764.936 µs。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

### 局限与回退

split-KV 需要额外 combine kernel，当前测量按 split/combine 各自 min 求和；shared card 噪声及口径差异需要正式 runner 复核。HEAD_BLOCK/BLOCK_N 组合受 UB/live tile 限制，过大 tile 会编译失败；opt-1.3b-b1 仍受单核 MTE2 与 launch 地板限制。尚未与现有 AscendNPU-IR 40.877% MBU 在新口径下对照。

### 下一步

先用官方 runner 对 7 例 verify + 3/15/1GiB 复测，以 opt-1.3b-b1-float16、opt-1.3b-b16-float16、serving-kv1k-float16 为分档基准；后续验证 split 参数与 head-block 组合，保留标准为 7 例全过且均值提升、无单例明显回退。

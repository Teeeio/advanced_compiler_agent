# SamplingFromProbsFwdOp

[项目进度](../README.md) · [提交材料 431629f9](https://github.com/Teeeio/advanced_compiler_agent/tree/431629f99a0663fe7c423ba26a565ae72c9c2336/operators/SamplingFromProbsFwdOp/submission) · 2026-12-29

[![SamplingFromProbsFwdOp · MBU 与用例覆盖](../versions/SamplingFromProbsFwdOp/431629f99a0663fe7c423ba26a565ae72c9c2336.svg)](../versions/SamplingFromProbsFwdOp/431629f99a0663fe7c423ba26a565ae72c9c2336.svg)

**自动摘录**　本轮　12-18 最优版实现（draws.py + draw_reduce.py + op wrapper）：单… · 下一步　在合规 950PR 环境用官方 runner 对 7 例（先 llama-8b-b256…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 7 例待验证，尚无正确性或性能结论。

**下一步**　在合规 950PR 环境用官方 runner 对 7 例（先 llama-8b-b256、llama-8b-b1、ds-v3-b17）做 --verify-only 和 3/15/1 GiB 计时，按新峰值 1.6 TB/s 复算 MBU 后定 S3/S4。

**提交说明**　12-18 最优版实现（draws.py + draw_reduce.py + op wrapper）：单 kernel 融合 parts+select、UB 内 chunk/16×512 子块和、按行块均衡派发、select lazy。历史开发口径 7 例 MBU events 75.99% / cont 99.44%（旧峰值 1586 GB/s，7/7 bitwise 一致）；尚未按官方 3/15/1 GiB 口径复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-b17` | offset 1 int64 · probs 17×129280 float32 · samples 17 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64` | offset 1 int64 · probs 64×201088 float32 · samples 64 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### Llama 8B · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1` | offset 1 int64 · probs 1×128256 float32 · samples 1 int32 · seed 1 int64 | — | 未提交 | — | — | — |
| `llama-8b-b256` | offset 1 int64 · probs 256×128256 float32 · samples 256 int32 · seed 1 int64 | — | 未提交 | — | — | — |
| `llama-8b-b64` | offset 1 int64 · probs 64×128256 float32 · samples 64 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### 通用场景 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama2-7b-b100` | offset 1 int64 · probs 100×32000 float32 · samples 100 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128` | offset 1 int64 · probs 128×151936 float32 · samples 128 int32 · seed 1 int64 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`SamplingFromProbsFwdOp` 为从概率分布的采样（含 chain/speculative 路径，7 个官方用例）。当前 12-18 版：① **单 kernel 融合 parts+select**：`blocks=min(batch, cores)`，每 block 独占整行，block 内完成 parts 与 select，所有 `(row, part)` job 展平进一条 `T.Pipelined(num_stages=3)`，去掉 GM `W` 往返与第二次 launch；按行块均衡启发式派发（b1/b64/b256/qwen/llama2 走融合，gpt-b64 与 ds-b17 保留双 kernel）。② **parts 优化**：32 KB→64 KB DMA job（两个 8192 chunk）+ 两条独立累加链 + 3 级流水，两块和用一次 `vst2` 写出规避多次标量 `vsts` 的 507035。③ **子块和与 lazy select**：每 job 写 64-lane pack（lanes 0..15 为 16 个 512 宽子块和，lane16 为 chunk 总和）到 128-float `sums_ub`，select 只扫描命中的 512 floats；`_draw_fast` 在 residual=False 路径去掉逐块 `update_mask`/`vsel`/`lastp`，改为 `blocks-1` 次无掩码主循环 + 无条件尾块 + 兜底命中时重扫的 SimdVF 帧。

### 实测结果

历史开发口径（旧峰值 1.586 TB/s，bench5 同款 events/cont，卡 2，7/7 verified 且 7/7 输出逐 bit 相同，12-18）：7 例平均 MBU events **75.99%** / cont **99.44%**；MFU events 0.1007% / cont 0.1318%（roofline 上限约 0.13%）。逐例 cont MBU：`llama-8b-b1` 2.53%、`llama-8b-b64` 121.35%、`llama-8b-b256` 187.05%、`qwen3-235b-b128` 163.72%、`gpt-oss-120b-b64` 129.78%、`ds-v3-b17` 31.32%、`llama2-7b-b100` 60.37%。对照 12-14 版同进程 A/B：cont 几何平均 1.224×（b1 1.66×、b64 1.21×、b256 1.31×、qwen 1.08×、llama2 1.45×、gpt/ds 1.00×），累计相对库内移植版约 2.24×。cont >100% 来自 manifest 只计一次输入读而实际 L2 驻留反复读（L2 读上限 3.87 TB/s，分母 1.586 TB/s）。

### 局限与回退

- 小 batch b1/ds 受单/双 kernel 发射与 host 间隙限制（b1 仅 2.5% MBU）；gpt/ds 受行块均衡限制保留双 kernel 路径。
- 已否决：gpt/ds 跨 block 原子协作融合（正确但 0.42×）、未展平的行间重启流水（0.87–0.93×）、子块和放双 kernel select（仅 ~5%）、直接融合 gpt/ds（0.86–0.97×）、stages=2（0.995×）等；代码保持融合版本。
- 新官方口径 3/15/1 GiB + 1.6 TB/s 与旧 cont/events 口径不同，历史数字不能直接作为本轮实测；`llama2-7b-b100` 等用例 id 需与冻结清单映射核对。

### 下一步

先对 `llama-8b-b256`、`llama-8b-b64`、`llama-8b-b1`、`qwen3-235b-b128`、`gpt-oss-120b-b64`、`ds-v3-b17`、`llama2-7b-b100` 跑官方 verify，再按 3/15/1 GiB 计时；若新口径均值 ≥90% 可申请 S4，否则按短板（b1/ds 发射地板或 gpt/ds 均衡）继续或转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。

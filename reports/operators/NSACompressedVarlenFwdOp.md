# NSACompressedVarlenFwdOp

[项目进度](../README.md) · [提交材料 0b5555d0](https://github.com/Teeeio/advanced_compiler_agent/tree/0b5555d06cae6c9a872cd51d151119513a6ed75e/operators/NSACompressedVarlenFwdOp/submission) · 2026-12-31

[![NSACompressedVarlenFwdOp · MBU 与用例覆盖](../versions/NSACompressedVarlenFwdOp/0b5555d06cae6c9a872cd51d151119513a6ed75e.svg)](../versions/NSACompressedVarlenFwdOp/0b5555d06cae6c9a872cd51d151119513a6ed75e.svg)

**自动摘录**　本轮　合并 8 个 token 和 32 个查询头，共享压缩 K/V · 下一步　用等长和变长请求对照各核任务数、尾块占用及归一化耗时，复核空行与跨请求边界

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 liqianrui · AscendNPU-IR

**本轮验证**　共 3 例，正确性通过 3 例。

**平均 MBU 99.235%**，相对 90% 目标的余量为 9.235 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 3 例中，2 例的 MBU 达到 90%。最低的两例依次为 `prefill-ragged-bfloat16`（87.365%）、`prefill-4x1k-float16`（104.480%）。

**下一步**　用等长和变长请求对照各核任务数、尾块占用及归一化耗时，复核空行与跨请求边界。

**提交说明**　合并 8 个 token 和 32 个查询头，共享压缩 K/V。Q 分四片，配合 L0B 双缓冲组织 Cube 和 Vector 流水，长请求保留分块在线 softmax。3/3 例通过全部输出及输入保护检查。等权平均 MBU 99.235%，其中 2 例达到 90%。

[本路线历史最佳 99.235%](https://github.com/Teeeio/advanced_compiler_agent/commit/0b5555d06cae6c9a872cd51d151119513a6ed75e)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 3/3 · MBU 99.235%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-4x1k-float16` | bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 float16 · lse 4096×32 float16 · o 4096×32×128 float16 · offsets 5 int32 · q 4096×32×128 float16 · scale=0.08838834764831845 · token_indices 4096×2 int32 · v_cmp 128×2×128 float16 | 0.001953 | tileops | 40.399 | 104.480% | +14.480 |
| `prefill-8x1k-float16` | bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 float16 · lse 8192×32 float16 · o 8192×32×128 float16 · offsets 9 int32 · q 8192×32×128 float16 · scale=0.08838834764831845 · token_indices 8192×2 int32 · v_cmp 256×2×128 float16 | 0.001953 | tileops | 79.745 | 105.861% | +15.861 |
| `prefill-ragged-bfloat16` | bs=32 · chunk_offsets 3 int32 · k_cmp 33×2×128 bfloat16 · lse 1024×32 bfloat16 · o 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v_cmp 33×2×128 bfloat16 | 0.01562 | tileops | 12.079 | 87.365% | -2.635 |

## 提交者的分析与经验

### NSACompressedVarlenFwdOp · AscendNPU-IR

### 优化原理

合并 8 个 token 和 32 个查询头，共享压缩 K/V。Q 分四片，配合 L0B 双缓冲组织 Cube 和 Vector 流水，长请求保留分块在线 softmax。 旧包的输入种子包含轮次后缀。本次以新仓冻结种子重建输入，校验 o 和 lse 两个输出。

### 实测结果

3/3 例通过全部输出及输入保护检查。等权平均 MBU 99.235%，其中 2 例达到 90%。最低为 prefill-ragged-bfloat16（87.365%），最高为 prefill-8x1k-float16（105.861%）。

| case_id | 平均 μs | MFU | 有效 MBU | 最大绝对误差 |
|---|---:|---:|---:|---:|
| prefill-8x1k-float16 | 79.745 | 7.082% | 105.861% | 0.001953125 |
| prefill-4x1k-float16 | 40.399 | 6.990% | 104.480% | 0.001953125 |
| prefill-ragged-bfloat16 | 12.079 | 3.612% | 87.365% | 0.015625 |

按官方用例和种子对照 PyTorch NPU 参考。预热 3 次，每次调用前在计时窗口外冲刷 1 GiB，保留 15 次 FFTS 设备区间并集。各例用算术平均时延计算双指标，再对用例等权平均。固定分母为 378.4704 TFLOP/s 与 1.6 TB/s。有效 MBU 使用逻辑字节，包含可能由缓存承担的访问。

### 局限与回退

变长输入会改变各块有效工作量。仅凭三个形状无法断言差距全部来自负载不均。LSE 按 token 优先写回，空行须为零。 平台默认频率，未执行锁频和同输入 GPU 对照。本轮为 S4 开发候选，正式验收另行复测。 表中保留全部低于目标的输入。旧口径记录仅用于追溯，见[原实现与变更](https://github.com/xiaolv-667/advanced_compiler_agent/pull/23)。

### 下一步

用等长和变长请求对照各核任务数、尾块占用及归一化耗时，复核空行与跨请求边界。

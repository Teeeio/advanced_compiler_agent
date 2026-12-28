# AmaxFwdOp

[项目进度](../README.md) · [提交材料 4c3aa7c8](https://github.com/Teeeio/advanced_compiler_agent/tree/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission) · 2026-12-25

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wuzhipeng · AscendNPU-IR

**本轮验证**　共 5 例，正确性通过 5 例。

**平均 MBU 76.216%**，距 90% 目标还差 13.784 个百分点。

已测 5 例中，1 例的 MBU 达到 90%。最低的两例依次为 `3d-multidim-float16`（53.410%）、`long-seq-bfloat16`（55.665%）。

**当前阻塞**　等待空闲且稳定的 950PR，独占和锁频待确认。

**下一步**　先测长序列 BF16，再做三维 FP16 交错对照。

**提交说明**　保留 R55 实现及 R56 全量对照成绩。R60 合并写回尚无稳定增益。

[本路线历史最佳 76.216%](https://github.com/Teeeio/advanced_compiler_agent/commit/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 5/5 · MBU 76.216%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `3d-multidim-float16` | dim=[0, 2] · keepdim=False · output 128 float16 · x 4×128×4096 float16 | 0 | odd | 4.908 | 53.410% | -36.590 |
| `hidden-state-bfloat16` | dim=-1 · keepdim=False · output 2048 bfloat16 · x 2048×4096 bfloat16 | 0 | local | 11.938 | 87.857% | -2.143 |
| `hidden-state-float16` | dim=-1 · keepdim=False · output 2048 float16 · x 2048×4096 float16 | 0 | wide2 | 11.989 | 87.479% | -2.521 |
| `long-seq-bfloat16` | dim=-1 · keepdim=False · output 64 bfloat16 · x 64×32768 bfloat16 | 0 | issue24 | 4.709 | 55.665% | -34.335 |
| `mlp-intermediate-float32` | dim=-1 · keepdim=False · output 2048 float32 · x 2048×11008 float32 | 0 | tree | 58.308 | 96.670% | +6.670 |

## 提交者的分析与经验

### 优化原理

`long-seq-bfloat16` 将 64 行分成两个 32 行区间，每个区间由 8 个块各处理 3 行、4 个块各处理 2 行。每行独立发起 64 KiB 读取，使用 MTE2 到 Vector 的事件控制消费顺序，每块合并写回。三维 FP16 按 26 块划分，分别归约四个平面的数据。

### 实测结果

R56 对 R55 原版做完整复测，5 例正确性通过，平均 MBU 76.2163%，距 90% 差 13.7837 个百分点。`long-seq-bfloat16` 和 `3d-multidim-float16` 分别为 55.6649% 和 53.4105%，是当前主要差距。只有 `mlp-intermediate-float32` 达到 90%。

### 局限与回退

交错安排长短块的 weave 候选在同轮全量测试中得到 76.1792%，低于原版，保留原版。两个短用例的全输入搬运探针约为 4.19 和 4.18 微秒，其中仍有同步与尾部写回，不能当作纯带宽下限。开发环境未锁频，宿主机独占情况未核实。

### 下一步

先比较不同并行分块下的完整读取和写回耗时。交替运行相同实现检查噪声，再单独改变访存路径。只有同一版本全部 5 例复测并排除其他用例回退后才更新最佳实现。

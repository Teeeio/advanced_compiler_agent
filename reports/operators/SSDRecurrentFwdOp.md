# SSDRecurrentFwdOp

[项目进度](../README.md) · [提交材料 eef4396f](https://github.com/Teeeio/advanced_compiler_agent/tree/eef4396f7211d136098ae3f86215d3408b1adec1/operators/SSDRecurrentFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 4 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 4 条记录平均 MBU 91.3726%，不计入本轮成绩。

**下一步**　先验证 scans.py 选中的实现及最终状态，再对 4 例逐一验证并计时。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 4 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 4 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | A 64×64×128 float32 · B_in 1×1×128 bfloat16 · C_in 1×1×128 bfloat16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 bfloat16 · y_out 1×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-float16` | A 64×64×128 float32 · B_in 1×1×128 float16 · C_in 1×1×128 float16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 float16 · y_out 1×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-float16` | A 80×64×128 float32 · B_in 8×1×128 float16 · C_in 8×1×128 float16 · dt 8×80×64 float32 · state 8×80×64×128 float32 · x 8×80×64 float16 · y_out 8×80×64 float32 | — | 未提交 | — | — | — |
| `mamba2-780m-float16` | A 48×64×128 float32 · B_in 32×1×128 float16 · C_in 32×1×128 float16 · dt 32×48×64 float32 · state 32×48×64×128 float32 · x 32×48×64 float16 · y_out 32×48×64 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### SSDRecurrentFwdOp · 迁移经验

### 优化原理

按状态分块，在递推时只取有效行，减少重复读写。状态传递与扫描入口需要使用配套版本。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/SSDRecurrentFwdOp/perf/perf_records.jsonl)，旧版 4 条记录的 MBU 均值为 91.3726%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `mamba2-1p3b-bfloat16` | 4.9230 | 80.3998 | 同名待核 |
| `mamba2-1p3b-float16` | 4.9580 | 79.8322 | 同名待核 |
| `mamba2-2p7b-float16` | 25.0990 | 112.0019 | 同名待核 |
| `mamba2-780m-float16` | 69.1880 | 93.2564 | 同名待核 |

### 局限与回退

新仓旧档尚未收录此次快照及其入口。保留 4 例历史均值，不能用其它 SSD 算子的成绩代替。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

先验证 scans.py 选中的实现及最终状态，再对 4 例逐一验证并计时。

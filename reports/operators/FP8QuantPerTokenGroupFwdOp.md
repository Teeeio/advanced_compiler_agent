# FP8QuantPerTokenGroupFwdOp

[项目进度](../README.md) · [提交材料 53f2b97d](https://github.com/Teeeio/advanced_compiler_agent/tree/53f2b97d26a7db0fb75da6014aaa4b56869b2432/operators/FP8QuantPerTokenGroupFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 5 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 5 条记录平均 MBU 22.4691%，不计入本轮成绩。

**下一步**　按 FP8QuantFwdOp 的种子验证量化输出和缩放系数，核对 BF16 与 FP16 分支。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 5 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 5 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kv-index-4k-float32` | input_tensor 1×4096×1×128 float32 · output_tensor 1×4096×1×128 float8_e4m3fn · scale_tensor 1×4096×1 float32 | — | 未提交 | — | — | — |
| `kv-index-8k-bfloat16` | input_tensor 1×8192×1×64 bfloat16 · output_tensor 1×8192×1×64 float8_e4m3fn · scale_tensor 1×8192×1 float32 | — | 未提交 | — | — | — |
| `kv-index-8k-float16` | input_tensor 1×8192×1×64 float16 · output_tensor 1×8192×1×64 float8_e4m3fn · scale_tensor 1×8192×1 float32 | — | 未提交 | — | — | — |
| `kv-index-context-chunk-bfloat16` | input_tensor 1×3072×1×128 bfloat16 · output_tensor 1×3072×1×128 float8_e4m3fn · scale_tensor 1×3072×1 float32 | — | 未提交 | — | — | — |
| `kv-index-context-chunk-float16` | input_tensor 1×3072×1×128 float16 · output_tensor 1×3072×1×128 float8_e4m3fn · scale_tensor 1×3072×1 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### FP8QuantPerTokenGroupFwdOp · 迁移经验

### 优化原理

每个 token 分组算绝对最大值和缩放系数，融合 FP8 转换及写回。小张量计时容易受启动开销影响。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/FP8QuantPerTokenGroupFwdOp/perf/perf_records.jsonl)，旧版 5 条记录的 MBU 均值为 22.4691%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `kv-index-4k-float32` | 5.5830 | 29.5296 | 同名待核 |
| `kv-index-8k-bfloat16` | 4.5500 | 22.0554 | 同名待核 |
| `kv-index-8k-float16` | 4.5170 | 22.2165 | 同名待核 |
| `kv-index-context-chunk-bfloat16` | 4.0670 | 18.3172 | 同名待核 |
| `kv-index-context-chunk-float16` | 3.6830 | 20.2270 | 同名待核 |

### 局限与回退

提交名与运行名不同。历史调优笔记不能证明所有数据类型均走同一优化分支。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

按 FP8QuantFwdOp 的种子验证量化输出和缩放系数，核对 BF16 与 FP16 分支。

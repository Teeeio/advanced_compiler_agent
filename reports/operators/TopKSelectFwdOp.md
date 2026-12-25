# TopKSelectFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/TopKSelectFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 3 例 · 平均 MBU ≥ 50%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py TopKSelectFwdOp --describe`


### DeepSeek-V3.2 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-topk-decode-b1` | ends 1×1 int32 · index_score 1×1×16384×1 float32 · indexes 1×1×1×2048 int32 · starts 1×1 int32 · topk=2048 | — | 未提交 | — | — | — |

### 通用场景 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-k1024` | ends 1×32768 int32 · index_score 1×32768×65536×1 float32 · indexes 1×32768×1×1024 int32 · starts 1×32768 int32 · topk=1024 | — | 未提交 | — | — | — |
| `prefill-k2048` | ends 1×32768 int32 · index_score 1×32768×65536×1 float32 · indexes 1×32768×1×2048 int32 · starts 1×32768 int32 · topk=2048 | — | 未提交 | — | — | — |

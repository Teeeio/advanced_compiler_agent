# MHCPreFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MHCPreFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 3 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MHCPreFwdOp --describe`


### 通用场景 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `hidden-1280` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 1×4 float32 · phi 5120×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 1×5120 bfloat16 · x_layer 1×1280 bfloat16 · x_res 1×5120 bfloat16 | — | 未提交 | — | — | — |
| `hidden-1920` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 2×4 float32 · phi 7680×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 2×7680 bfloat16 · x_layer 2×1920 bfloat16 · x_res 2×7680 bfloat16 | — | 未提交 | — | — | — |
| `hidden-2560` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 4×4 float32 · phi 10240×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 4×10240 bfloat16 · x_layer 4×2560 bfloat16 · x_res 4×10240 bfloat16 | — | 未提交 | — | — | — |

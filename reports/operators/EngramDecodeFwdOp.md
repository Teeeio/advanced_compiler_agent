# EngramDecodeFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/EngramDecodeFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 3 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py EngramDecodeFwdOp --describe`


### 通用场景 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-float16` | W_K 512×256 float16 · W_V 512×256 float16 · batch=1 · conv_kernel_size=4 · conv_state 1×12×256 float16 · conv_w 4×256 float16 · d=256 · d_mem=512 · dilation=3 · e_t 1×512 float16 · eps=1e-06 · h_t 1×256 float16 · max_conv_len=12 · new_conv_state 1×12×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · y_t 1×256 float16 | — | 未提交 | — | — | — |
| `serving-b4-float16` | W_K 1024×512 float16 · W_V 1024×512 float16 · batch=4 · conv_kernel_size=4 · conv_state 4×20×512 float16 · conv_w 4×512 float16 · d=512 · d_mem=1024 · dilation=5 · e_t 4×1024 float16 · eps=1e-06 · h_t 4×512 float16 · max_conv_len=20 · new_conv_state 4×20×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · y_t 4×512 float16 | — | 未提交 | — | — | — |
| `serving-b8-bfloat16` | W_K 512×256 bfloat16 · W_V 512×256 bfloat16 · batch=8 · conv_kernel_size=4 · conv_state 8×18×256 bfloat16 · conv_w 4×256 bfloat16 · d=256 · d_mem=512 · dilation=3 · e_t 8×512 bfloat16 · eps=1e-06 · h_t 8×256 bfloat16 · max_conv_len=18 · new_conv_state 8×18×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · y_t 8×256 bfloat16 | — | 未提交 | — | — | — |
